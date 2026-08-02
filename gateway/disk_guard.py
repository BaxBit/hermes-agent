"""Disk-space self-healing for the Hermes gateway.

Background
----------
On 2026-06-22 the Mac Mini gateway filled ``~/.hermes`` to 0 bytes free.
Every atomic write (``tempfile.mkstemp`` + ``os.replace``) then raised
``OSError [Errno 28] No space left on device``.  Because nothing caught
ENOSPC, the failure cascaded: the session index could not persist, the
confirmation handler crashed, ``/reset`` crashed, and the kanban
dispatcher ticks failed.  The existing maintenance (``maybe_auto_prune_
and_vacuum``) only ran *at startup* and was config-gated ``off``, so a
long-lived gateway (12 days uptime) never reclaimed anything.

This module makes the gateway self-healing along two axes:

1. **Pressure-driven cleanup** — :func:`reclaim_disk_space` is a janitor
   that prunes the known unbounded growers (pre-update snapshots, cron
   job output, legacy session transcripts, stale ``*.tmp`` leftovers,
   rotated logs) and VACUUMs ``state.db``.  :func:`ensure_free_space`
   runs it only when free space drops below a floor, so the steady state
   pays nothing.

2. **ENOSPC recovery** — :func:`enospc_retry` wraps a write so that a
   genuine "disk full" triggers an emergency reclaim and one retry
   instead of crashing the caller.

Everything here is defensive: no function raises on a cleanup error.
Failures are logged and reclaim moves on to the next target.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# ── Tunables ────────────────────────────────────────────────────────────
# Trigger an emergency reclaim when free space drops below either floor.
# Absolute floor catches the "almost full huge disk" case; the ratio floor
# catches small disks.  ENOSPC on this host happened at ~0 bytes free.
MIN_FREE_BYTES = 2 * 1024 ** 3          # 2 GiB
MIN_FREE_RATIO = 0.02                   # 2% of the volume

# Reclaim target after an ENOSPC: try to get at least this much headroom.
TARGET_FREE_BYTES = 1 * 1024 ** 3       # 1 GiB

# Retention windows for normal (non-aggressive) reclaim.  Aggressive mode
# (used on a true ENOSPC) shrinks these so we free space we'd normally keep.
SNAPSHOT_MAX_AGE_DAYS = 7               # ~/.hermes/state-snapshots/*
CRON_OUTPUT_MAX_AGE_DAYS = 3           # ~/.hermes/cron/output/**
SESSION_FILE_MAX_AGE_DAYS = 14         # legacy on-disk transcripts
TMP_MAX_AGE_HOURS = 6                   # orphaned *.tmp / .sessions_*.tmp
ROTATED_LOG_MAX_AGE_DAYS = 3           # *.log.N / dated log rotations

# Multiplier applied to the age windows in aggressive mode (fraction → keep
# less).  e.g. 0.0 means "delete regardless of age" for the safest targets.
AGGRESSIVE_AGE_FACTOR = 0.34


def _now() -> float:
    return time.time()


# ── Free-space probes ───────────────────────────────────────────────────

def disk_free_bytes(path: os.PathLike | str) -> int:
    """Return bytes free on the volume containing *path* (0 on error)."""
    try:
        return shutil.disk_usage(str(path)).free
    except OSError as exc:
        logger.debug("disk_usage(%s) failed: %s", path, exc)
        return 0


def disk_stats(path: os.PathLike | str) -> Dict[str, Any]:
    """Return ``{total, used, free, free_ratio}`` for *path*'s volume."""
    try:
        u = shutil.disk_usage(str(path))
        ratio = (u.free / u.total) if u.total else 0.0
        return {"total": u.total, "used": u.used, "free": u.free,
                "free_ratio": ratio}
    except OSError as exc:
        logger.debug("disk_usage(%s) failed: %s", path, exc)
        return {"total": 0, "used": 0, "free": 0, "free_ratio": 0.0}


def is_low_on_space(
    path: os.PathLike | str,
    *,
    min_free_bytes: int = MIN_FREE_BYTES,
    min_free_ratio: float = MIN_FREE_RATIO,
) -> bool:
    """True if *path*'s volume is below either the byte or ratio floor."""
    s = disk_stats(path)
    if s["total"] == 0:
        return False  # couldn't stat — don't trigger cleanup blindly
    return s["free"] < min_free_bytes or s["free_ratio"] < min_free_ratio


def is_enospc(exc: BaseException) -> bool:
    """True if *exc* (or its cause/context) is a 'No space left' error."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, OSError) and cur.errno == errno.ENOSPC:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


# ── Filesystem helpers (never raise) ────────────────────────────────────

def _path_size(p: Path) -> int:
    """Best-effort total bytes under *p* (file or directory)."""
    try:
        if p.is_file() or p.is_symlink():
            return p.stat(follow_symlinks=False).st_size
        total = 0
        for root, _dirs, files in os.walk(p):
            for name in files:
                try:
                    total += os.lstat(os.path.join(root, name)).st_size
                except OSError:
                    pass
        return total
    except OSError:
        return 0


def _remove(p: Path) -> int:
    """Delete *p* (file or tree). Returns bytes freed; never raises."""
    size = _path_size(p)
    try:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
        return size
    except OSError as exc:
        logger.debug("could not remove %s: %s", p, exc)
        return 0


def _age_seconds(p: Path) -> float:
    try:
        return _now() - p.stat().st_mtime
    except OSError:
        return 0.0


def _scaled_days(days: float, aggressive: bool) -> float:
    return days * AGGRESSIVE_AGE_FACTOR if aggressive else days


# ── Individual reclaim targets ──────────────────────────────────────────
# Each returns bytes freed and logs what it did.  Each is wrapped so one
# failing target never blocks the others.

def _reclaim_snapshots(home: Path, aggressive: bool) -> int:
    d = home / "state-snapshots"
    if not d.is_dir():
        return 0
    cutoff = _scaled_days(SNAPSHOT_MAX_AGE_DAYS, aggressive) * 86400
    freed = 0
    for child in d.iterdir():
        if _age_seconds(child) > cutoff:
            freed += _remove(child)
    return freed


def _reclaim_cron_output(home: Path, aggressive: bool) -> int:
    d = home / "cron" / "output"
    if not d.is_dir():
        return 0
    cutoff = _scaled_days(CRON_OUTPUT_MAX_AGE_DAYS, aggressive) * 86400
    freed = 0
    for root, _dirs, files in os.walk(d):
        for name in files:
            fp = Path(root) / name
            if _age_seconds(fp) > cutoff:
                freed += _remove(fp)
    # prune now-empty job dirs (but never the output root itself)
    for child in sorted(d.glob("**/*"), reverse=True):
        try:
            if child.is_dir() and not any(child.iterdir()):
                child.rmdir()
        except OSError:
            pass
    return freed


def _reclaim_session_files(home: Path, aggressive: bool) -> int:
    """Delete legacy on-disk transcripts. The live store is state.db; these
    ``*.jsonl`` / ``session_*.json`` / ``request_dump_*`` files are the
    legacy/fallback format and safe to prune by age."""
    d = home / "sessions"
    if not d.is_dir():
        return 0
    cutoff = _scaled_days(SESSION_FILE_MAX_AGE_DAYS, aggressive) * 86400
    freed = 0
    patterns = ("*.jsonl", "session_*.json", "request_dump_*")
    for pat in patterns:
        for fp in d.glob(pat):
            if fp.is_file() and _age_seconds(fp) > cutoff:
                freed += _remove(fp)
    return freed


def _reclaim_stale_tmp(home: Path, aggressive: bool) -> int:
    """Remove orphaned atomic-write temp files left by a crashed/killed
    writer (e.g. ``.sessions_*.tmp``). These are the exact artifacts an
    ENOSPC mid-write leaves behind."""
    cutoff = (TMP_MAX_AGE_HOURS * 3600) * (AGGRESSIVE_AGE_FACTOR if aggressive else 1.0)
    freed = 0
    search_dirs = [home, home / "sessions", home / "tmp", home / "state"]
    for d in search_dirs:
        if not d.is_dir():
            continue
        for fp in d.glob("*.tmp"):
            if fp.is_file() and _age_seconds(fp) > cutoff:
                freed += _remove(fp)
        for fp in d.glob(".*.tmp"):
            if fp.is_file() and _age_seconds(fp) > cutoff:
                freed += _remove(fp)
    return freed


def _reclaim_rotated_logs(home: Path, aggressive: bool) -> int:
    """Delete *rotated* log files only. The active ``*.log`` files are held
    open by launchd/this process; replacing or truncating them would detach
    the writer's fd (writes lost until restart), so we never touch them —
    we only remove already-rotated ``*.log.N`` / ``*.log.<date>`` files."""
    d = home / "logs"
    if not d.is_dir():
        return 0
    cutoff = _scaled_days(ROTATED_LOG_MAX_AGE_DAYS, aggressive) * 86400
    freed = 0
    for fp in d.iterdir():
        if not fp.is_file():
            continue
        name = fp.name
        # active logs look like "gateway.log" / "errors.log"; rotated logs
        # carry a suffix after ".log" (".log.1", ".log.2026-06-20", ".log.gz")
        if ".log." in name and _age_seconds(fp) > cutoff:
            freed += _remove(fp)
    return freed


def _reclaim_state_db(home: Path, aggressive: bool) -> int:
    """Prune old sessions from state.db and VACUUM to return freed pages to
    the filesystem. Returns bytes the DB file shrank by (>=0)."""
    db_path = home / "state.db"
    if not db_path.is_file():
        return 0
    before = _path_size(db_path)
    try:
        from hermes_state import SessionDB
        db = SessionDB()
        # Aggressive (true ENOSPC): shorter retention + force past the 24h
        # throttle by passing min_interval_hours=0.
        retention = 14 if aggressive else 30
        db.maybe_auto_prune_and_vacuum(
            retention_days=retention,
            min_interval_hours=0 if aggressive else 24,
            vacuum=True,
            sessions_dir=home / "sessions",
        )
    except Exception as exc:  # noqa: BLE001 — maintenance must never raise
        logger.warning("state.db reclaim failed: %s", exc)
        return 0
    after = _path_size(db_path)
    return max(0, before - after)


# Ordered safest → most aggressive. Stop early once we've freed enough.
_TARGETS: List[tuple[str, Callable[[Path, bool], int]]] = [
    ("stale_tmp", _reclaim_stale_tmp),
    ("snapshots", _reclaim_snapshots),
    ("cron_output", _reclaim_cron_output),
    ("rotated_logs", _reclaim_rotated_logs),
    ("session_files", _reclaim_session_files),
    ("state_db", _reclaim_state_db),
]


# ── Public API ──────────────────────────────────────────────────────────

def reclaim_disk_space(
    home: os.PathLike | str | None = None,
    *,
    aggressive: bool = False,
    target_free_bytes: int = 0,
) -> Dict[str, Any]:
    """Run the cleanup janitor over ``~/.hermes``.

    Args:
        home: Hermes home dir. Defaults to :func:`get_hermes_home`.
        aggressive: Shrink retention windows (used on a real ENOSPC).
        target_free_bytes: If >0, stop running targets early once the volume
            has at least this much free space. 0 runs every target.

    Returns a summary dict ``{freed_bytes, per_target, free_before,
    free_after, aggressive}``. Never raises.
    """
    if home is None:
        try:
            from hermes_constants import get_hermes_home
            home = get_hermes_home()
        except Exception:
            home = Path.home() / ".hermes"
    home = Path(home)

    free_before = disk_free_bytes(home)
    per_target: Dict[str, int] = {}
    total_freed = 0

    for name, fn in _TARGETS:
        try:
            freed = fn(home, aggressive)
        except Exception as exc:  # noqa: BLE001 — defensive: never abort sweep
            logger.warning("disk reclaim target %r failed: %s", name, exc)
            freed = 0
        if freed:
            per_target[name] = freed
            total_freed += freed
        # Early exit once we've cleared the target headroom.
        if target_free_bytes and disk_free_bytes(home) >= target_free_bytes:
            logger.info("disk reclaim reached target after %r", name)
            break

    free_after = disk_free_bytes(home)
    if total_freed:
        logger.info(
            "disk reclaim freed %.1f MiB (aggressive=%s): %s",
            total_freed / 1024 ** 2, aggressive,
            ", ".join(f"{k}={v // 1024**2}MiB" for k, v in per_target.items()),
        )
    return {
        "freed_bytes": total_freed,
        "per_target": per_target,
        "free_before": free_before,
        "free_after": free_after,
        "aggressive": aggressive,
    }


def ensure_free_space(
    path: os.PathLike | str,
    *,
    min_free_bytes: int = MIN_FREE_BYTES,
    min_free_ratio: float = MIN_FREE_RATIO,
    home: os.PathLike | str | None = None,
) -> bool:
    """Reclaim disk only if *path*'s volume is below the floor.

    Cheap to call frequently: a single ``statvfs`` when there's headroom.
    Returns True if there is adequate free space (after any reclaim)."""
    if not is_low_on_space(path, min_free_bytes=min_free_bytes,
                           min_free_ratio=min_free_ratio):
        return True
    logger.warning(
        "low disk space on %s (free=%d bytes) — running reclaim",
        path, disk_free_bytes(path),
    )
    reclaim_disk_space(home or _home_for(path), target_free_bytes=min_free_bytes)
    return not is_low_on_space(path, min_free_bytes=min_free_bytes,
                               min_free_ratio=min_free_ratio)


def _home_for(path: os.PathLike | str) -> Path:
    """Best-effort: map an arbitrary write path back to the Hermes home."""
    try:
        from hermes_constants import get_hermes_home
        return get_hermes_home()
    except Exception:
        p = Path(path)
        # walk up to a ".hermes" ancestor if present
        for anc in [p, *p.parents]:
            if anc.name == ".hermes":
                return anc
        return Path.home() / ".hermes"


def enospc_retry(
    fn: Callable[[], T],
    *,
    path: os.PathLike | str | None = None,
    home: os.PathLike | str | None = None,
) -> T:
    """Call *fn*; on a genuine ENOSPC, emergency-reclaim and retry once.

    Use to wrap critical persistence (session index, state writes) so a
    transient full disk self-heals instead of crashing the caller. Any
    non-ENOSPC exception, and a second ENOSPC, propagate unchanged.
    """
    try:
        return fn()
    except BaseException as exc:  # noqa: BLE001
        if not is_enospc(exc):
            raise
        resolved_home = home or (_home_for(path) if path else None)
        logger.error(
            "ENOSPC during write%s — emergency disk reclaim + retry",
            f" to {path}" if path else "",
        )
        reclaim_disk_space(resolved_home, aggressive=True,
                           target_free_bytes=TARGET_FREE_BYTES)
        return fn()
