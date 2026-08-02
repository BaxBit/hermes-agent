"""Monitored-bot channel ingestion (monitor_bot_ids / monitor_bot_names /
monitor_channel_suffixes / monitor_prompt).

These tests drive the real ``SlackAdapter._handle_slack_message`` code path
with mocked Slack Web API calls, mirroring the seam used by
``test_slack_channel_session_scope.py``.  The feature under test: posts from
an allowlisted monitoring bot (e.g. the BitReserve Platform alert bot) in
channels whose names end with a configured suffix (``-dev``/``-staging``/
``-prod``) must be ingested in full — bypassing both the allow_bots gate and
the @mention requirement — while every other bot/human gating rule stays
unchanged.
"""
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter, _apply_yaml_config


MONITOR_BOT = "B_MONITOR"
OTHER_BOT = "B_OTHER"


@pytest.fixture
def adapter():
    config = PlatformConfig(enabled=True, token="xoxb-fake-token")
    a = SlackAdapter(config)
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._bot_user_id = "U_BOT"
    a._running = True
    a.handle_message = AsyncMock()
    # Monitored-bot config (config.extra wins over env in the helpers)
    a.config.extra["monitor_bot_ids"] = MONITOR_BOT
    a.config.extra["monitor_channel_suffixes"] = "-dev,-staging,-prod"
    a.config.extra["monitor_prompt"] = "MONITOR-PROMPT: fix it autonomously"
    return a


def _mock_channel_name(adapter, mapping):
    """Route conversations.info through a name mapping."""
    async def _info(channel):
        name = mapping.get(channel)
        if name is None:
            raise RuntimeError("channel_not_found")
        return {"channel": {"id": channel, "name": name}}

    client = AsyncMock()
    client.conversations_info = AsyncMock(side_effect=_info)
    adapter._get_client = MagicMock(return_value=client)
    return client


def _bot_event(
    channel="C_DEV",
    bot_id=MONITOR_BOT,
    text="",
    ts="1700000000.000100",
    thread_ts=None,
    attachments=None,
    bot_profile=None,
    user=None,
):
    event = {
        "channel": channel,
        "channel_type": "channel",
        "bot_id": bot_id,
        "text": text,
        "ts": ts,
    }
    if thread_ts is not None:
        event["thread_ts"] = thread_ts
    if attachments is not None:
        event["attachments"] = attachments
    if bot_profile is not None:
        event["bot_profile"] = bot_profile
    if user is not None:
        event["user"] = user
    return event


async def _drive(adapter, event, captured):
    adapter.handle_message = AsyncMock(side_effect=lambda e: captured.append(e))
    with patch.object(
        adapter, "_resolve_user_name", new=AsyncMock(return_value="somebot")
    ), patch.object(
        adapter, "_fetch_thread_parent_text", new=AsyncMock(return_value=None)
    ):
        await adapter._handle_slack_message(event)


class TestMonitoredBotGating:
    @pytest.mark.asyncio
    async def test_allowlisted_bot_in_dev_channel_is_ingested(self, adapter):
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        alert = {
            "fallback": "[DEV] Cron Edge Function Failure Detected",
            "text": "3 failed response(s): sync-strike-deposit-status HTTP 404",
        }
        await _drive(
            adapter, _bot_event(text="", attachments=[alert]), captured
        )
        assert len(captured) == 1, "monitored bot post was dropped"
        msg = captured[0]
        # Full content: attachment payload must be flattened into text even
        # though the top-level text field is empty (the historical failure).
        assert "sync-strike-deposit-status" in msg.text
        assert msg.source.is_bot is True

    @pytest.mark.asyncio
    async def test_each_suffix_matches(self, adapter):
        _mock_channel_name(
            adapter,
            {
                "C1": "deposits-dev",
                "C2": "payouts-staging",
                "C3": "monitoring-prod",
            },
        )
        captured = []
        for i, chan in enumerate(("C1", "C2", "C3")):
            await _drive(
                adapter,
                _bot_event(channel=chan, text="alert", ts=f"1700000001.{i:06d}"),
                captured,
            )
        assert len(captured) == 3

    @pytest.mark.asyncio
    async def test_allowlisted_bot_in_unmatched_channel_is_dropped(self, adapter):
        _mock_channel_name(adapter, {"C_GEN": "general"})
        captured = []
        await _drive(adapter, _bot_event(channel="C_GEN", text="alert"), captured)
        assert captured == []

    @pytest.mark.asyncio
    async def test_non_allowlisted_bot_is_dropped(self, adapter):
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        await _drive(adapter, _bot_event(bot_id=OTHER_BOT, text="spam"), captured)
        assert captured == []

    @pytest.mark.asyncio
    async def test_own_message_never_ingested(self, adapter):
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        await _drive(
            adapter,
            _bot_event(text="echo", user="U_BOT"),
            captured,
        )
        assert captured == [], "self-authored bot message must never echo-loop"

    @pytest.mark.asyncio
    async def test_bot_name_substring_match(self, adapter):
        adapter.config.extra["monitor_bot_ids"] = ""
        adapter.config.extra["monitor_bot_names"] = "bitreserve platform"
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        await _drive(
            adapter,
            _bot_event(
                bot_id="B_ROTATED",
                text="alert",
                bot_profile={"name": "BitReserve Platform (prod)"},
            ),
            captured,
        )
        assert len(captured) == 1

    @pytest.mark.asyncio
    async def test_human_message_still_requires_mention(self, adapter):
        """The monitored-bot bypass must not loosen human gating."""
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        human = {
            "channel": "C_DEV",
            "channel_type": "channel",
            "user": "U_HUMAN",
            "text": "just chatting, no mention",
            "ts": "1700000002.000001",
        }
        await _drive(adapter, human, captured)
        assert captured == []

    @pytest.mark.asyncio
    async def test_monitor_prompt_injected_as_channel_prompt(self, adapter):
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        await _drive(adapter, _bot_event(text="alert"), captured)
        assert captured[0].channel_prompt == "MONITOR-PROMPT: fix it autonomously"

    @pytest.mark.asyncio
    async def test_explicit_channel_prompt_wins_over_monitor_prompt(self, adapter):
        adapter.config.extra["channel_prompts"] = {"C_DEV": "CHANNEL-SPECIFIC"}
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        await _drive(adapter, _bot_event(text="alert"), captured)
        assert captured[0].channel_prompt == "CHANNEL-SPECIFIC"

    @pytest.mark.asyncio
    async def test_dm_never_monitored(self, adapter):
        captured = []
        await _drive(
            adapter,
            _bot_event(channel="D_DM", text="alert"),
            captured,
        )
        assert captured == []

    @pytest.mark.asyncio
    async def test_feature_off_without_suffixes(self, adapter):
        adapter.config.extra["monitor_channel_suffixes"] = ""
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        await _drive(adapter, _bot_event(text="alert"), captured)
        assert captured == []

    @pytest.mark.asyncio
    async def test_thread_reply_in_busy_thread_is_ingested(self, adapter):
        """A monitored bot posting INTO an existing long thread must still be
        ingested, and the thread-parent lookup must not break processing."""
        _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        captured = []
        adapter.handle_message = AsyncMock(side_effect=lambda e: captured.append(e))
        # Simulate a busy thread: parent text resolution walks a big thread —
        # return a real parent to exercise the reply_to_text path.
        with patch.object(
            adapter, "_resolve_user_name", new=AsyncMock(return_value="somebot")
        ), patch.object(
            adapter,
            "_fetch_thread_parent_text",
            new=AsyncMock(return_value="parent alert body"),
        ):
            await adapter._handle_slack_message(
                _bot_event(
                    text="follow-up alert",
                    ts="1700000003.000500",
                    thread_ts="1700000003.000001",
                )
            )
        assert len(captured) == 1
        assert captured[0].reply_to_text == "parent alert body"


class TestMonitoredHelpers:
    def test_csv_and_list_parsing(self, adapter):
        adapter.config.extra["monitor_bot_ids"] = ["B1", " B2 ", ""]
        assert adapter._slack_monitor_bot_ids() == {"B1", "B2"}
        adapter.config.extra["monitor_channel_suffixes"] = "-Dev, -PROD"
        assert set(adapter._slack_monitor_channel_suffixes()) == {"-dev", "-prod"}

    def test_env_fallback(self, adapter, monkeypatch):
        adapter.config.extra.pop("monitor_bot_ids", None)
        monkeypatch.setenv("SLACK_MONITOR_BOT_IDS", "B_ENV1,B_ENV2")
        assert adapter._slack_monitor_bot_ids() == {"B_ENV1", "B_ENV2"}

    @pytest.mark.asyncio
    async def test_channel_name_cached(self, adapter):
        client = _mock_channel_name(adapter, {"C_DEV": "monitoring-dev"})
        assert await adapter._slack_channel_name("C_DEV") == "monitoring-dev"
        assert await adapter._slack_channel_name("C_DEV") == "monitoring-dev"
        assert client.conversations_info.await_count == 1

    @pytest.mark.asyncio
    async def test_lookup_failure_not_cached(self, adapter):
        client = _mock_channel_name(adapter, {})
        assert await adapter._slack_channel_name("C_X") == ""
        assert await adapter._slack_channel_name("C_X") == ""
        assert client.conversations_info.await_count == 2, (
            "transient conversations.info failures must not be cached"
        )

    @pytest.mark.asyncio
    async def test_suffix_match_case_insensitive(self, adapter):
        _mock_channel_name(adapter, {"C_UP": "Deposits-PROD"})
        assert await adapter._is_monitored_bot_event(
            _bot_event(channel="C_UP", text="x")
        )


class TestApplyYamlConfigMonitorKeys:
    def test_exports_env(self, monkeypatch):
        for var in (
            "SLACK_MONITOR_BOT_IDS",
            "SLACK_MONITOR_BOT_NAMES",
            "SLACK_MONITOR_CHANNEL_SUFFIXES",
            "SLACK_MONITOR_PROMPT",
        ):
            monkeypatch.delenv(var, raising=False)
        _apply_yaml_config(
            {},
            {
                "monitor_bot_ids": ["B1", "B2"],
                "monitor_bot_names": "bitreserve platform",
                "monitor_channel_suffixes": "-dev,-staging,-prod",
                "monitor_prompt": "do the thing",
            },
        )
        assert os.environ["SLACK_MONITOR_BOT_IDS"] == "B1,B2"
        assert os.environ["SLACK_MONITOR_BOT_NAMES"] == "bitreserve platform"
        assert os.environ["SLACK_MONITOR_CHANNEL_SUFFIXES"] == "-dev,-staging,-prod"
        assert os.environ["SLACK_MONITOR_PROMPT"] == "do the thing"

    def test_env_takes_precedence(self, monkeypatch):
        monkeypatch.setenv("SLACK_MONITOR_BOT_IDS", "B_EXPLICIT")
        _apply_yaml_config({}, {"monitor_bot_ids": "B_YAML"})
        assert os.environ["SLACK_MONITOR_BOT_IDS"] == "B_EXPLICIT"
