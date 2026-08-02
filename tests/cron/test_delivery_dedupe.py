"""Tests for cron delivery duplicate suppression."""

import hashlib
import json

from cron import scheduler


def _job(**overrides):
    job = {
        "id": "job-1",
        "delivery_dedupe": {
            "enabled": True,
            "window_hours": 24,
            "patterns": [
                {"name": "doppler-token-ci", "regex": r"DOPPLER_TOKEN_CI|issue\s+#2000|PR\s+#2001"},
                {"id": "vendor-blocker", "all": ["vendor"], "any": ["credential", "token"]},
            ],
        },
    }
    job.update(overrides)
    return job


def test_exact_duplicate_suppressed_within_window(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "_hermes_home", tmp_path)
    job = _job(delivery_dedupe={"enabled": True, "window_hours": 24, "patterns": []})
    content = "same heartbeat decision"

    suppress, keys = scheduler._should_suppress_delivery(job, content)
    assert suppress is False

    scheduler._record_delivery_dedupe(job, content, keys)

    suppress, keys = scheduler._should_suppress_delivery(job, content)
    assert suppress is True
    assert keys == ["sha256:" + hashlib.sha256(content.encode("utf-8")).hexdigest()]


def test_pattern_duplicate_suppresses_rephrased_blocker(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "_hermes_home", tmp_path)
    first = "Decision needed: provision DOPPLER_TOKEN_CI for issue #2000."
    second = "Still blocked on PR #2001 because the Doppler token is absent."
    job = _job()

    suppress, keys = scheduler._should_suppress_delivery(job, first)
    assert suppress is False
    assert "pattern:doppler-token-ci" in keys
    scheduler._record_delivery_dedupe(job, first, keys)

    suppress, keys = scheduler._should_suppress_delivery(job, second)
    assert suppress is True
    assert "pattern:doppler-token-ci" in keys


def test_window_hours_zero_suppresses_without_expiry(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "_hermes_home", tmp_path)
    content = "Vendor credential blocker"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    state_path = tmp_path / "cron" / scheduler.DELIVERY_DEDUPE_FILE
    state_path.parent.mkdir(parents=True)
    state_path.write_text(
        json.dumps(
            {
                "job-1": {
                    f"sha256:{digest}": {
                        "content_sha256": digest,
                        "last_sent_at": "2000-01-01T00:00:00",
                        "last_sent_ts": 946684800,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    suppress, _keys = scheduler._should_suppress_delivery(
        _job(delivery_dedupe={"enabled": True, "window_hours": 0}),
        content,
    )
    assert suppress is True


def test_expired_duplicate_can_deliver_again(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "_hermes_home", tmp_path)
    content = "old exact heartbeat"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    state_path = tmp_path / "cron" / scheduler.DELIVERY_DEDUPE_FILE
    state_path.parent.mkdir(parents=True)
    state_path.write_text(
        json.dumps(
            {
                "job-1": {
                    f"sha256:{digest}": {
                        "content_sha256": digest,
                        "last_sent_at": "2000-01-01T00:00:00",
                        "last_sent_ts": 946684800,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    suppress, _keys = scheduler._should_suppress_delivery(
        _job(delivery_dedupe={"enabled": True, "window_hours": 1, "patterns": []}),
        content,
    )
    assert suppress is False
