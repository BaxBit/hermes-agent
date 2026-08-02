"""Tests for gateway.disk_guard — the disk-space self-healing janitor.

Covers the 2026-06-22 ENOSPC incident's regression surface:
  * free-space probes and the low-space decision
  * ENOSPC detection through exception chains
  * each reclaim target prunes by age and leaves fresh data alone
  * ensure_free_space only reclaims under pressure
  * enospc_retry reclaims + retries exactly once, and only on ENOSPC
"""

from __future__ import annotations

import errno
import os
import time
from pathlib import Path

import pytest

from gateway import disk_guard as dg


def _age_file(path: Path, days: float) -> None:
    """Backdate a file's mtime by *days*."""
    past = time.time() - days * 86400
    os.utime(path, (past, past))


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A fake ~/.hermes with the dirs the janitor knows about."""
    for sub in ("state-snapshots", "cron/output/job1", "sessions", "logs",
                "tmp", "state"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return tmp_path


# ── probes ───────────────────────────────────────────────────────────────

def test_disk_free_bytes_positive(tmp_path: Path):
    assert dg.disk_free_bytes(tmp_path) > 0


def test_disk_stats_shape(tmp_path: Path):
    s = dg.disk_stats(tmp_path)
    assert set(s) == {"total", "used", "free", "free_ratio"}
    assert 0.0 <= s["free_ratio"] <= 1.0


def test_is_low_on_space_thresholds(tmp_path: Path):
    # Impossibly high floor → always "low"; zero floors → never low.
    assert dg.is_low_on_space(tmp_path, min_free_bytes=10 ** 18,
                              min_free_ratio=0.0) is True
    assert dg.is_low_on_space(tmp_path, min_free_bytes=0,
                              min_free_ratio=0.0) is False


def test_is_low_on_space_unstat_able_is_false(monkeypatch):
    monkeypatch.setattr(dg, "disk_stats",
                        lambda p: {"total": 0, "used": 0, "free": 0,
                                   "free_ratio": 0.0})
    assert dg.is_low_on_space("/nonexistent") is False


# ── ENOSPC detection ──────────────────────────────────────────────────────

def test_is_enospc_direct():
    assert dg.is_enospc(OSError(errno.ENOSPC, "No space left")) is True


def test_is_enospc_other_oserror():
    assert dg.is_enospc(OSError(errno.EACCES, "denied")) is False


def test_is_enospc_through_chain():
    try:
        try:
            raise OSError(errno.ENOSPC, "full")
        except OSError as inner:
            raise RuntimeError("wrapper") from inner
    except RuntimeError as exc:
        assert dg.is_enospc(exc) is True


def test_is_enospc_cyclic_chain_terminates():
    a = OSError(errno.EACCES, "a")
    b = RuntimeError("b")
    a.__context__ = b
    b.__context__ = a  # cycle
    assert dg.is_enospc(a) is False  # must not hang


# ── reclaim targets ───────────────────────────────────────────────────────

def test_reclaim_snapshots_by_age(home: Path):
    old = home / "state-snapshots" / "20260101-000000-pre-update"
    old.mkdir()
    (old / "state.db").write_bytes(b"x" * 4096)
    _age_file(old, dg.SNAPSHOT_MAX_AGE_DAYS + 5)

    fresh = home / "state-snapshots" / "fresh"
    fresh.mkdir()
    (fresh / "state.db").write_bytes(b"y" * 4096)

    freed = dg._reclaim_snapshots(home, aggressive=False)
    assert freed >= 4096
    assert not old.exists()
    assert fresh.exists()  # within retention → kept


def test_reclaim_cron_output_prunes_old_files_and_empty_dirs(home: Path):
    job = home / "cron" / "output" / "job1"
    old = job / "old.log"
    old.write_bytes(b"z" * 8192)
    _age_file(old, dg.CRON_OUTPUT_MAX_AGE_DAYS + 2)
    new = job / "new.log"
    new.write_bytes(b"z" * 100)

    freed = dg._reclaim_cron_output(home, aggressive=False)
    assert freed >= 8192
    assert not old.exists()
    assert new.exists()
    assert (home / "cron" / "output").is_dir()  # root preserved


def test_reclaim_session_files_legacy_patterns(home: Path):
    s = home / "sessions"
    for name in ("20260101_120000_abc.jsonl", "session_20260101_120000.json",
                 "request_dump_1"):
        f = s / name
        f.write_bytes(b"d" * 2048)
        _age_file(f, dg.SESSION_FILE_MAX_AGE_DAYS + 1)
    keep = s / "session_recent.json"
    keep.write_bytes(b"d" * 2048)

    freed = dg._reclaim_session_files(home, aggressive=False)
    assert freed >= 3 * 2048
    assert keep.exists()


def test_reclaim_stale_tmp(home: Path):
    t = home / "sessions" / ".sessions_abcd.tmp"
    t.write_bytes(b"t" * 1024)
    _age_file(t, 0.0)  # fresh tmp is left alone
    assert dg._reclaim_stale_tmp(home, aggressive=False) == 0

    _age_file(t, 1.0)  # 1 day old > 6h window
    freed = dg._reclaim_stale_tmp(home, aggressive=False)
    assert freed >= 1024
    assert not t.exists()


def test_reclaim_rotated_logs_spares_active(home: Path):
    logs = home / "logs"
    active = logs / "gateway.error.log"
    active.write_bytes(b"a" * 4096)
    rotated = logs / "gateway.error.log.1"
    rotated.write_bytes(b"r" * 4096)
    _age_file(active, dg.ROTATED_LOG_MAX_AGE_DAYS + 5)
    _age_file(rotated, dg.ROTATED_LOG_MAX_AGE_DAYS + 5)

    freed = dg._reclaim_rotated_logs(home, aggressive=False)
    assert freed >= 4096
    assert active.exists()        # active log never touched
    assert not rotated.exists()   # rotated log pruned


def test_reclaim_target_failure_is_isolated(home: Path, monkeypatch):
    """One failing target must not abort the whole sweep."""
    def boom(_home, _aggressive):
        raise RuntimeError("kaboom")
    monkeypatch.setattr(dg, "_reclaim_snapshots", boom)
    # should still complete and return a summary
    out = dg.reclaim_disk_space(home)
    assert "freed_bytes" in out


# ── orchestration ─────────────────────────────────────────────────────────

def test_ensure_free_space_noop_when_healthy(home: Path, monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(dg, "is_low_on_space", lambda *a, **k: False)
    monkeypatch.setattr(dg, "reclaim_disk_space",
                        lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    assert dg.ensure_free_space(home) is True
    assert called["n"] == 0  # never reclaimed when healthy


def test_ensure_free_space_reclaims_under_pressure(home: Path, monkeypatch):
    called = {"n": 0}
    # low before reclaim, healthy after
    states = iter([True, False])
    monkeypatch.setattr(dg, "is_low_on_space",
                        lambda *a, **k: next(states, False))
    monkeypatch.setattr(dg, "reclaim_disk_space",
                        lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    assert dg.ensure_free_space(home) is True
    assert called["n"] == 1


def test_enospc_retry_success_no_reclaim(monkeypatch):
    called = {"reclaim": 0}
    monkeypatch.setattr(dg, "reclaim_disk_space",
                        lambda *a, **k: called.__setitem__("reclaim", 1))
    assert dg.enospc_retry(lambda: "ok") == "ok"
    assert called["reclaim"] == 0


def test_enospc_retry_recovers_after_reclaim(monkeypatch):
    calls = {"n": 0, "reclaim": 0}
    monkeypatch.setattr(dg, "reclaim_disk_space",
                        lambda *a, **k: calls.__setitem__("reclaim", calls["reclaim"] + 1))

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(errno.ENOSPC, "No space left")
        return "recovered"

    assert dg.enospc_retry(flaky, home="/tmp") == "recovered"
    assert calls["n"] == 2
    assert calls["reclaim"] == 1


def test_enospc_retry_non_enospc_propagates(monkeypatch):
    monkeypatch.setattr(dg, "reclaim_disk_space", lambda *a, **k: None)

    def bad():
        raise ValueError("unrelated")

    with pytest.raises(ValueError):
        dg.enospc_retry(bad)


def test_enospc_retry_persistent_enospc_reraises(monkeypatch):
    monkeypatch.setattr(dg, "reclaim_disk_space", lambda *a, **k: None)

    def always_full():
        raise OSError(errno.ENOSPC, "No space left")

    with pytest.raises(OSError) as ei:
        dg.enospc_retry(always_full, home="/tmp")
    assert ei.value.errno == errno.ENOSPC
