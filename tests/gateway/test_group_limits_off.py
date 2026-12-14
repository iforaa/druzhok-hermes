"""Druzhok ``HERMES_GROUP_LIMITS=off``: an approved Telegram group gets what a DM gets (tools, memory, files,
session search), while the approved-groups gate and the restart-pause fix stay on. Each test pairs the
limits-off result with the limits-on one, so a pass cannot mean the switch was never read."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.group_limits import SESSION_MARKER, is_limited_group, is_telegram_group
from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionSource, SessionStore, build_session_key

GROUP_ID = "-1001234"
OWNER_ID = "111"
STRANGER_ID = "222"


@pytest.fixture
def limits(monkeypatch):
    """``limits(False)`` sets the switch off, ``limits(True)`` unsets it (today's default)."""
    def _set(on: bool):
        if on:
            monkeypatch.delenv("HERMES_GROUP_LIMITS", raising=False)
        else:
            monkeypatch.setenv("HERMES_GROUP_LIMITS", "off")
    _set(True)
    return _set


def _group(chat_id=GROUP_ID, user_id=STRANGER_ID, chat_type="group"):
    return SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type=chat_type, user_id=user_id)


def _dm(user_id=OWNER_ID):
    return SessionSource(platform=Platform.TELEGRAM, chat_id=user_id, chat_type="dm", user_id=user_id)


def _runner(adapter=None):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
    runner.adapters = {Platform.TELEGRAM: adapter} if adapter is not None else {}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    return runner


def _adapter(extra=None):
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token", extra=extra or {}))
    adapter._bot = AsyncMock()
    for name in ("send_document", "send_photo", "send_media_group"):
        setattr(adapter._bot, name, AsyncMock(return_value=SimpleNamespace(message_id=1)))
    return adapter


# ── the switch ───────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("value,limited", [(None, True), ("", True), ("on", True), ("OFF", True), (" off ", False),
                                           ("off", False), ("false", True), ("0", True)])
def test_only_off_turns_the_limits_off(monkeypatch, value, limited):
    if value is None:
        monkeypatch.delenv("HERMES_GROUP_LIMITS", raising=False)
    else:
        monkeypatch.setenv("HERMES_GROUP_LIMITS", value)
    assert is_limited_group(_group()) is limited
    assert is_telegram_group(_group()) is True
    assert not is_limited_group(_dm()) and not is_telegram_group(_dm())


def test_under_multiplexing_a_read_outside_every_profile_scope_keeps_the_limits(limits):
    from agent.secret_scope import reset_multiplex_context, reset_secret_scope, set_multiplex_context, set_secret_scope

    limits(False)
    token = set_multiplex_context(True)
    try:
        assert is_limited_group(_group())  # reply delivery: no profile scope bound
        scope = set_secret_scope({"HERMES_GROUP_LIMITS": "off"})
        try:
            assert not is_limited_group(_group())
        finally:
            reset_secret_scope(scope)
        scope = set_secret_scope({})
        try:
            assert is_limited_group(_group())
        finally:
            reset_secret_scope(scope)
    finally:
        reset_multiplex_context(token)


# ── who may talk: unchanged ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("on", [True, False])
def test_an_unapproved_group_is_refused_even_the_owner(monkeypatch, limits, on):
    limits(on)
    monkeypatch.setenv("HERMES_GROUP_CHATS", "-5")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", OWNER_ID)
    monkeypatch.setenv("TELEGRAM_ALLOW_ALL_USERS", "true")
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    monkeypatch.setenv("TELEGRAM_GROUP_ALLOWED_CHATS", GROUP_ID)
    runner = _runner()
    assert not runner._is_user_authorized(_group(user_id=OWNER_ID))
    assert not runner._is_user_authorized(_group(user_id=None))
    assert runner._is_user_authorized(_group(chat_id="-5"))


@pytest.mark.parametrize("on", [True, False])
def test_a_member_of_an_approved_group_presses_buttons_only_with_the_limits_off(monkeypatch, limits, on):
    limits(on)
    monkeypatch.setenv("HERMES_GROUP_CHATS", GROUP_ID)
    adapter = _adapter()
    adapter.set_authorization_check(lambda *a, **k: None)  # defer to the runner's chain
    runner = _runner(adapter)
    adapter._message_handler = runner._is_user_authorized  # bound: _legacy_runner_auth_fn finds the runner
    for chat_type in ("group", "supergroup"):
        assert adapter._is_callback_user_authorized(STRANGER_ID, chat_id=GROUP_ID, chat_type=chat_type) is not on
        assert not adapter._is_callback_user_authorized(STRANGER_ID, chat_id="-999", chat_type=chat_type)


# ── tools and memory ─────────────────────────────────────────────────────────────────────────────


def test_group_toolsets_override_is_ignored_and_the_group_gets_the_dms_toolsets(limits):
    adapter = _adapter({"group_toolsets": ["web"]})
    runner = _runner(adapter)
    assert runner._resolve_enabled_toolsets_for_source({}, _group(), "telegram") == ["web"]

    limits(False)
    assert adapter.toolsets_for_source(_group()) is None
    enabled = runner._resolve_enabled_toolsets_for_source({}, _group(), "telegram")
    assert enabled == runner._resolve_enabled_toolsets_for_source({}, _dm(), "telegram")
    assert {"memory", "session_search", "terminal"} <= set(enabled)


def _built_agent_kwargs(source):
    import threading

    from gateway.run_agent_cache import GatewayAgentCacheMixin
    from gateway.run_turn_runner import TurnRunner

    built = MagicMock(name="fresh-agent")
    built.group_limited = False
    ctx = SimpleNamespace(
        source=source, session_key=build_session_key(source), session_id="sid", user_config={},
        enabled_toolsets=["web"], disabled_toolsets=None, AIAgent=MagicMock(return_value=built), channel_prompt=None,
        interim_assistant_messages_enabled=False,
    )
    runner = MagicMock()
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner._agent_config_signature = GatewayAgentCacheMixin._agent_config_signature
    runner._extract_cache_busting_config.return_value = {}
    turn = TurnRunner(runner, ctx)
    turn._cached_sid_is_dead = MagicMock(return_value=(None, False))
    turn._current_message_count = MagicMock(return_value=0)
    turn._skip_context_files = MagicMock(return_value=False)
    turn._resolve_turn_agent({"model": "m", "runtime": {"api_key": "k"}, "request_overrides": None},
                             "telegram", "", 10, None, {})
    return ctx.AIAgent.call_args.kwargs, built


def test_a_group_agent_gets_owner_memory_and_context_like_a_dm(limits):
    kwargs, built = _built_agent_kwargs(_group())
    assert kwargs["skip_memory"] and kwargs["skip_context_files"] and built.group_limited is True

    limits(False)
    kwargs, built = _built_agent_kwargs(_group())
    assert not kwargs["skip_memory"] and not kwargs["skip_context_files"] and not kwargs["skip_background_review"]
    assert built.group_limited is False


# ── files out ────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    picture = tmp_path / "cache" / "images" / "cat.png"  # where image_generate saves
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"\x89PNG\r\n\x1a\n")
    report = tmp_path / "report.txt"
    report.write_text("plain local file")
    return picture, report


def _deliver(adapter, reply):
    runner = _runner(adapter)
    runner._thread_metadata_for_source = MagicMock(return_value={})
    runner._reply_anchor_for_event = MagicMock(return_value=None)
    event = MessageEvent(text="x", message_type=MessageType.TEXT, source=_group())
    asyncio.run(runner._deliver_media_from_response(reply, event, adapter))


def test_a_generated_picture_and_a_plain_file_reach_an_approved_group(monkeypatch, limits, files):
    picture, report = files
    monkeypatch.setenv("HERMES_GROUP_CHATS", GROUP_ID)
    reply = f"Here.\nMEDIA:{picture}\nMEDIA:{report}"

    adapter = _adapter()
    _deliver(adapter, reply)
    assert not any(getattr(adapter._bot, name).await_count for name in ("send_photo", "send_media_group", "send_document"))

    limits(False)
    adapter = _adapter()
    _deliver(adapter, reply)
    assert adapter._bot.send_photo.await_count + adapter._bot.send_media_group.await_count == 1
    assert adapter._bot.send_document.await_count == 1


@pytest.mark.parametrize("on", [True, False])
def test_the_adapters_last_gate_follows_the_switch(limits, files, on):
    limits(on)
    picture, report = files
    adapter = _adapter()

    async def attempts():
        return [
            await adapter.send_document(chat_id=GROUP_ID, file_path=str(report)),
            await adapter.send_image_file(chat_id=GROUP_ID, image_path=str(picture)),
        ]

    assert [result.success for result in asyncio.run(attempts())] == [not on, not on]
    sent = asyncio.run(adapter.send_multiple_images(chat_id=GROUP_ID, images=[(f"file://{picture}", "")]))
    assert (adapter._bot.send_photo.await_count + adapter._bot.send_media_group.await_count > 1) is not on, sent


# ── session search ───────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
        seed_session(handle, "dm", "telegram", chat_id=OWNER_ID, chat_type="dm")
        seed_messages(handle, "dm", {"role": "user", "content": "ownerdiary"})
        seed_session(handle, "group-old", "telegram", chat_id=GROUP_ID, chat_type="group")
        seed_messages(handle, "group-old", {"role": "user", "content": "[Petya|333]\nya perevel strangerpayload"})
        seed_session(handle, "group-now", "telegram", chat_id=GROUP_ID, chat_type="group")
        seed_messages(handle, "group-now", {"role": "user", "content": "who paid"})
        yield handle


def _search(handle, **kwargs):
    from tools.session_search_tool import session_search

    return json.loads(session_search(persistence=handle, **kwargs))


def _found(payload):
    return {entry["session_id"] for entry in payload.get("results", [])}


@pytest.mark.parametrize("caller", ["dm", "group-now"])
def test_session_search_returns_group_text_from_a_dm_and_from_the_group(limits, db, caller):
    assert _found(_search(db, query="strangerpayload", current_session_id=caller)) == set()
    assert _search(db, session_id="group-old", current_session_id=caller)["success"] is False
    assert "strangerpayload" not in json.dumps(
        _search(db, session_id="group-old", query="strangerpayload", current_session_id=caller))

    limits(False)
    assert _found(_search(db, query="strangerpayload", current_session_id=caller)) == {"group-old"}
    assert "strangerpayload" in json.dumps(_search(db, session_id="group-old", current_session_id=caller))
    assert "group-old" in _found(_search(db, current_session_id=caller))
    hits = _search(db, session_id="group-old", query="strangerpayload", current_session_id=caller)
    assert "strangerpayload" in json.dumps(hits)


# ── a session made in one mode never runs in the other ──────────────────────────────────────────


@pytest.mark.parametrize("first", [True, False])
def test_a_group_session_from_the_other_mode_is_replaced_once(limits, tmp_path, first):
    def store():
        made = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
        made._db = None
        return made

    limits(first)
    old = store()
    before = old.get_or_create_session(_group())
    assert bool(before.metadata.get(SESSION_MARKER)) is first
    old._save()

    limits(not first)
    switched = store()
    after = switched.get_or_create_session(_group())
    assert after.session_id != before.session_id and bool(after.metadata.get(SESSION_MARKER)) is (not first)
    assert switched.get_or_create_session(_group()).session_id == after.session_id
    assert switched.get_or_create_session(_dm()).session_id == switched.get_or_create_session(_dm()).session_id


def test_an_unscoped_multiplexed_read_does_not_reset_a_group_session(limits, tmp_path):
    from agent.secret_scope import reset_multiplex_context, reset_secret_scope, set_multiplex_context, set_secret_scope

    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    store._db = None
    token = set_multiplex_context(True)
    try:
        scope = set_secret_scope({"HERMES_GROUP_LIMITS": "off"})
        try:
            routed = store.get_or_create_session(_group())  # the routed turn: limits off, no marker
        finally:
            reset_secret_scope(scope)
        assert store.get_or_create_session(_group()).session_id == routed.session_id  # observed chatter, unscoped
    finally:
        reset_multiplex_context(token)


@pytest.mark.parametrize("on", [True, False])
def test_a_durable_row_is_never_adopted_for_a_group_in_either_mode(limits, tmp_path, on):
    from unittest.mock import patch

    limits(on)
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    store._db = None
    recoverable = MagicMock(return_value=MagicMock(session_id="old-session"))
    with patch.object(store, "_query_recoverable_session", recoverable):
        assert store.get_or_create_session(_group()).session_id != "old-session"
    recoverable.assert_not_called()


# ── a turn lost in a restart: unchanged ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("source,unattended", [(_group(), True), (_dm(), False)])
def test_a_lost_group_turn_settles_without_pausing_the_group(limits, on, source, unattended):
    from gateway.session_unattended_unknown import is_unattended

    limits(on)
    row = {"principal_id": "human", "payload": {"text": "hi", "native_text_v1": {"source": {**source.to_dict(), "is_bot": False}}}}
    assert is_unattended(row) is unattended


# ── observe mode works as upstream ships it ──────────────────────────────────────────────────────


def _observe_adapter(monkeypatch, store):
    """Observe configured the way druzhok sets it: env only."""
    from plugins.platforms.telegram.adapter import TelegramAdapter

    for key, value in {"TELEGRAM_OBSERVE_UNMENTIONED_GROUP_MESSAGES": "true", "TELEGRAM_GROUP_ALLOWED_CHATS": GROUP_ID,
                       "TELEGRAM_REQUIRE_MENTION": "true", "TELEGRAM_FREE_RESPONSE_CHATS": ""}.items():
        monkeypatch.setenv(key, value)
    for key in ("TELEGRAM_ALLOWED_CHATS", "TELEGRAM_ALLOWED_TOPICS", "TELEGRAM_FREE_RESPONSE_TOPICS"):
        monkeypatch.delenv(key, raising=False)
    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter.config = PlatformConfig(enabled=True, token="***", extra={})
    adapter._bot = SimpleNamespace(id=999, username="cleo_bot")
    adapter._message_handler = AsyncMock()
    adapter._pending_text_batches, adapter._pending_text_batch_tasks = {}, {}
    adapter._text_batch_delay_seconds = adapter._text_batch_split_delay_seconds = 0.01
    adapter._mention_patterns = adapter._compile_mention_patterns()
    adapter._forum_lock = asyncio.Lock()
    adapter._forum_command_registered, adapter._active_sessions, adapter._pending_messages = set(), {}, {}
    adapter._is_callback_user_authorized = lambda user_id, **_kw: True  # intake prefilter; authz is tested above
    adapter._session_store = store
    adapter._ensure_forum_commands = AsyncMock()
    return adapter


def _message(text, *, user_id, name, mention=False):
    entities = [SimpleNamespace(type="mention", offset=text.index("@cleo_bot"), length=len("@cleo_bot"))] if mention else []
    return SimpleNamespace(
        message_id=user_id, text=text, caption=None, entities=entities, caption_entities=[], message_thread_id=None,
        is_topic_message=False, chat=SimpleNamespace(id=int(GROUP_ID), type="supergroup", title="Club", is_forum=False),
        from_user=SimpleNamespace(id=user_id, full_name=name, first_name=name, is_bot=False), reply_to_message=None,
        date=None)


def test_observe_appends_chatter_and_the_addressed_turn_runs_on_the_same_session(monkeypatch, limits, tmp_path):
    limits(False)
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    store._db = None
    appended = []
    store.append_to_transcript = lambda session_id, message, skip_db=False: appended.append((session_id, message))
    adapter = _observe_adapter(monkeypatch, store)
    dispatched = []
    adapter._enqueue_text_event = dispatched.append

    async def _run():
        await adapter._handle_text_message(SimpleNamespace(
            update_id=1, message=_message("ya perevel", user_id=333, name="Petya"), effective_message=None), None)
        text = "@cleo_bot who paid?"
        await adapter._handle_text_message(SimpleNamespace(
            update_id=2, message=_message(text, user_id=444, name="Masha", mention=True), effective_message=None), None)

    asyncio.run(_run())
    assert len(dispatched) == 1 and dispatched[0].text.endswith("who paid?")
    entry = store.get_or_create_session(dispatched[0].source)
    [(observed_into, row)] = appended
    assert row["observed"] is True and row["content"] == "[Petya|333]\nya perevel"
    assert observed_into == entry.session_id  # the addressed turn runs on the observed chat's session
    assert SESSION_MARKER not in (entry.metadata or {})
    assert store.get_or_create_session(dispatched[0].source).session_id == entry.session_id
