"""``inject_message(origin=...)`` into the owner's Telegram DM, authorized the way a deployed bot is:
``TELEGRAM_ALLOWED_USERS=<owner>`` with ``TELEGRAM_ALLOW_ALL_USERS`` on, so the fork's DM guard (allow-all
opens groups only; a DM still needs the allowlist or pairing) is live. Real GatewayRunner, TelegramAdapter,
SessionAuthority and authorization; only the agent turn is replaced.

The origin is a DM: a Telegram group origin is decided by the approved-group list alone
(``gateway/group_limits.py``), so it is not this path.
"""
import asyncio

import pytest
import hermes_yaml as yaml

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.waiting import async_wait_until

PLUGIN = "host-events"
OWNER = "424242"
STRANGER = "777"


def _context(home) -> tuple[PluginContext, PluginManager]:
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"entries": {PLUGIN: {"allow_gateway_injection": True}}},
    }), encoding="utf-8")
    manager = PluginManager(scope_key=str(home))
    return PluginContext(PluginManifest(name=PLUGIN, key=PLUGIN, source="user"), manager), manager


@pytest.mark.asyncio
async def test_an_owner_dm_origin_passes_real_authorization_and_runs_a_turn(monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from hermes_constants import get_hermes_home
    from plugins.platforms.telegram.adapter import TelegramAdapter

    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", OWNER)
    monkeypatch.setenv("TELEGRAM_ALLOW_ALL_USERS", "true")  # the DM guard: DMs still need the allowlist
    runner = GatewayRunner(GatewayConfig())
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))
    sent = []

    async def send(chat_id, content, reply_to=None, metadata=None):
        sent.append((str(chat_id), content))
        return SendResult(success=True, message_id=str(len(sent)))
    monkeypatch.setattr(adapter, "send", send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    executed = []

    async def turn(event, source, quick_key, run_generation):
        executed.append(event.text)
        captured = execution_result.get()
        if captured is not None:
            captured["result"] = {"final_response": f"reply to {event.text}", "messages": []}
        return f"reply to {event.text}"
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)

    ctx, manager = _context(get_hermes_home())
    runner._gateway_loop = asyncio.get_running_loop()
    runner._running = True
    manager.set_gateway_message_injector(runner, runner._schedule_plugin_message_injection)

    owner_dm = adapter.build_source(chat_id=OWNER, chat_type="dm", user_id=OWNER)
    stranger_dm = adapter.build_source(chat_id=STRANGER, chat_type="dm", user_id=STRANGER)
    assert runner._plugin_injection_authorized(owner_dm, plugin_id=PLUGIN, target="owner") is True
    assert runner._plugin_injection_authorized(stranger_dm, plugin_id=PLUGIN, target="stranger") is False

    # The owner has talked to the bot (a deployed bot's DM always has), so the FIFO can admit there.
    await adapter.handle_message(MessageEvent(text="hi", source=owner_dm, message_id="1"))
    await async_wait_until(lambda: "hi" in executed, timeout=10, what="the owner's own turn")

    origin = {"platform": "telegram", "chat_id": OWNER, "chat_type": "dm", "user_id": OWNER}
    assert await asyncio.to_thread(ctx.inject_message, "[event] song accepted", origin=origin, ref="7:1") is True
    await async_wait_until(lambda: "[event] song accepted" in executed, timeout=10, what="the injected turn")
    await async_wait_until(lambda: (OWNER, "reply to [event] song accepted") in sent, timeout=10,
                           what="the injected turn's reply in the owner's DM")

    # No widening: a stranger's DM origin is refused however the plugin asks.
    stranger = {"platform": "telegram", "chat_id": STRANGER, "chat_type": "dm", "user_id": STRANGER}
    assert await asyncio.to_thread(ctx.inject_message, "[event] x", origin=stranger, ref="8:2") is False
