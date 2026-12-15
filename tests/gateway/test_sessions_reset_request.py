"""Fork: a sessions-reset request in HERMES_HOME starts every conversation of the home afresh at boot."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import AsyncSessionStore, SessionSource, SessionStore, build_session_key
from gateway.sessions_reset_request import REQUEST_FILE, apply_sessions_reset_request
from hermes_constants import get_hermes_home
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import wait_until

CHAT = "4242"
TOPIC = "77"
DM = SessionSource(platform=Platform.TELEGRAM, chat_id=CHAT, chat_type="dm", user_id=CHAT)
GROUP = SessionSource(platform=Platform.TELEGRAM, chat_id="-100500", chat_type="group", user_id="9")
TOPIC_DM = SessionSource(platform=Platform.TELEGRAM, chat_id=CHAT, chat_type="dm", user_id=CHAT, thread_id=TOPIC)
# A Slack DM that once ran and has no route any more: restart recovery would reopen it by its key.
STRAY = SessionSource(platform=Platform.SLACK, chat_id="D1", chat_type="dm", user_id="U1")


def _store(home: Path) -> SessionStore:
    return SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())


def _runner(store: SessionStore):
    return SimpleNamespace(config=GatewayConfig(), session_store=store, async_session_store=AsyncSessionStore(store))


def _request(home: Path, at: float) -> Path:
    path = home / REQUEST_FILE
    path.write_text(f"{int(at)}\n", encoding="ascii")
    return path


def _routed(store: SessionStore, source: SessionSource) -> str:
    entry = store.get_or_create_session(source)
    seed_messages(store.persistence, entry.session_id, {"role": "user", "content": "the secret word is pear"})
    return entry.session_id


def _bound_topic(store: SessionStore) -> str:
    sid = _routed(store, TOPIC_DM)
    store.persistence.routing.bind_topic(chat_id=CHAT, thread_id=TOPIC, user_id=CHAT,
                                        session_key=build_session_key(TOPIC_DM), session_id=sid)
    return sid


def _stray_row(store: SessionStore) -> str:
    sid = seed_session(store.persistence, "stray-slack", "slack", user_id="U1", chat_id="D1", chat_type="dm",
                       session_key=build_session_key(STRAY))
    seed_messages(store.persistence, sid, {"role": "user", "content": "older chat"})
    return sid


def _past_request(home: Path) -> Path:
    # Whole seconds, rounded up: everything seeded so far began before the request.
    return _request(home, int(time.time()) + 1)


@pytest.mark.asyncio
async def test_reset_rotates_every_conversation_and_nothing_recovers_them():
    home = Path(get_hermes_home())
    store = _store(home)
    old = {"dm": _routed(store, DM), "group": _routed(store, GROUP), "topic": _bound_topic(store),
           "stray": _stray_row(store)}
    request = _past_request(home)

    await apply_sessions_reset_request(_runner(store))

    assert not request.exists()
    for sid in old.values():
        assert session_row(store.persistence, sid)["end_reason"] == "session_reset"
    topic_now = store.peek_session_id(build_session_key(TOPIC_DM))
    assert store.persistence.routing.get_topic_binding(chat_id=CHAT, thread_id=TOPIC).session_id == topic_now
    store.close_all_db_handles()
    restarted = _store(home)  # the next message after the restart
    for source in (DM, GROUP, TOPIC_DM, STRAY):
        assert restarted.get_or_create_session(source).session_id not in old.values()
    restarted.close_all_db_handles()


@pytest.mark.asyncio
async def test_failed_state_db_write_keeps_the_request(monkeypatch):
    home = Path(get_hermes_home())
    store = _store(home)
    old = _routed(store, DM)
    request = _past_request(home)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("disk I/O error")

    # The store swallows a failed routing save and keeps its in-memory route; only state.db tells.
    monkeypatch.setattr(store.persistence.routing, "replace_routing_entries", refuse)
    await apply_sessions_reset_request(_runner(store))

    assert request.exists()
    assert store.peek_session_id(build_session_key(DM)) != old  # memory looks reset
    durable = store.persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
    assert old in durable[build_session_key(DM)]  # state.db does not
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_retry_leaves_a_conversation_begun_after_the_request():
    home = Path(get_hermes_home())
    store = _store(home)
    old = _routed(store, DM)
    request = _past_request(home)
    requested_at = int(request.read_text())
    wait_until(lambda: time.time() > requested_at, timeout=5)
    fresh = _routed(store, GROUP)  # the user wrote after the clear, before the request was applied

    await apply_sessions_reset_request(_runner(store))

    assert not request.exists()
    assert session_row(store.persistence, old)["end_reason"] == "session_reset"
    assert store.peek_session_id(build_session_key(GROUP)) == fresh
    assert session_row(store.persistence, fresh)["ended_at"] is None
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_no_request_changes_nothing():
    home = Path(get_hermes_home())
    store = _store(home)
    old = _routed(store, DM)

    await apply_sessions_reset_request(_runner(store))

    assert store.peek_session_id(build_session_key(DM)) == old
    assert session_row(store.persistence, old)["ended_at"] is None
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_linked_request_is_ignored(tmp_path):
    home = Path(get_hermes_home())
    store = _store(home)
    old = _routed(store, DM)
    target = _request(tmp_path, time.time() + 60)
    (home / REQUEST_FILE).symlink_to(target)

    await apply_sessions_reset_request(_runner(store))

    assert (home / REQUEST_FILE).is_symlink()
    assert store.peek_session_id(build_session_key(DM)) == old
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_empty_request_is_dated_by_its_mtime():
    home = Path(get_hermes_home())
    store = _store(home)
    old = _routed(store, DM)
    old_started = session_row(store.persistence, old)["started_at"]
    wait_until(lambda: time.time() > old_started + 0.01, timeout=5)
    fresh = _routed(store, GROUP)
    request = home / REQUEST_FILE
    request.write_bytes(b"")
    between = old_started + 0.005  # after the DM began, before the group did
    os.utime(request, (between, between))

    await apply_sessions_reset_request(_runner(store))

    assert not request.exists()
    assert session_row(store.persistence, old)["end_reason"] == "session_reset"
    assert store.peek_session_id(build_session_key(GROUP)) == fresh
    store.close_all_db_handles()


def _dated_between(home: Path, store: SessionStore, earlier: str, content: bytes) -> Path:
    """A request whose mtime falls after *earlier* began and before anything seeded after this returns."""
    began = session_row(store.persistence, earlier)["started_at"]
    request = home / REQUEST_FILE
    request.write_bytes(content)
    os.utime(request, (began + 0.005, began + 0.005))
    wait_until(lambda: time.time() > began + 0.01, timeout=5)
    return request


@pytest.mark.asyncio
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a mode-0 file")
async def test_an_unreadable_request_is_dated_by_its_mtime_and_never_raises():
    home = Path(get_hermes_home())
    store = _store(home)
    old = _routed(store, DM)
    request = _dated_between(home, store, old, f"{int(time.time()) + 3600}".encode())
    fresh = _routed(store, GROUP)
    request.chmod(0)
    try:
        await apply_sessions_reset_request(_runner(store))
    finally:
        if request.exists():
            request.chmod(0o600)

    assert not request.exists()
    assert session_row(store.persistence, old)["end_reason"] == "session_reset"
    assert store.peek_session_id(build_session_key(GROUP)) == fresh  # dated by mtime, not by the content
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_continuation_carrying_an_inherited_marker_dates_from_its_root():
    home = Path(get_hermes_home())
    store = _store(home)
    root = _stray_row(store)
    inherited = {"_reset_from": "an-older-conversation"}  # what every /new child carries, copied on compression
    raw_holder(store.persistence)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET model_config = ?, ended_at = ?, end_reason = 'compression' WHERE id = ?",
        (json.dumps(inherited), time.time(), root)))
    request = _dated_between(home, store, root, b"")
    tip = seed_session(store.persistence, "stray-tip", "slack", user_id="U1", chat_id="D1", chat_type="dm",
                       session_key=build_session_key(STRAY), parent_session_id=root, model_config=inherited)
    seed_messages(store.persistence, tip, {"role": "user", "content": "summary of the older chat"})

    await apply_sessions_reset_request(_runner(store))

    assert not request.exists()
    assert session_row(store.persistence, tip)["end_reason"] == "session_reset"
    assert session_row(store.persistence, root)["end_reason"] == "compression"
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_compressed_handoff_parent_keeps_its_compression_end():
    home = Path(get_hermes_home())
    store = _store(home)
    parent = _stray_row(store)
    raw_holder(store.persistence)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET handoff_state = 'completed', ended_at = ?, end_reason = 'compression' WHERE id = ?",
        (time.time(), parent)))
    tip = seed_session(store.persistence, "stray-tip", "slack", user_id="U1", chat_id="D1", chat_type="dm",
                       session_key=build_session_key(STRAY), parent_session_id=parent)
    seed_messages(store.persistence, tip, {"role": "user", "content": "continued"})
    request = _past_request(home)

    await apply_sessions_reset_request(_runner(store))

    assert not request.exists()  # the tip's reset end fences the parent
    assert session_row(store.persistence, parent)["end_reason"] == "compression"
    assert session_row(store.persistence, tip)["end_reason"] == "session_reset"
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_handed_off_row_closed_by_its_source_stops_being_recoverable():
    home = Path(get_hermes_home())
    store = _store(home)
    sid = _stray_row(store)
    # A completed handoff keeps its row recoverable over the terminal end its source stamped.
    raw_holder(store.persistence)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET handoff_state = 'completed', ended_at = ?, end_reason = 'cli_close' WHERE id = ?",
        (time.time(), sid)))
    request = _past_request(home)

    await apply_sessions_reset_request(_runner(store))

    assert not request.exists()
    assert session_row(store.persistence, sid)["end_reason"] == "session_reset"
    assert store.get_or_create_session(STRAY).session_id != sid
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_pre_v3_topic_table_is_migrated_and_rebound():
    home = Path(get_hermes_home())
    store = _store(home)
    old = _routed(store, TOPIC_DM)
    key = build_session_key(TOPIC_DM)

    def downgrade(conn):
        conn.execute("DROP TABLE IF EXISTS telegram_dm_topic_bindings")
        conn.execute("""CREATE TABLE telegram_dm_topic_bindings (
            chat_id TEXT NOT NULL, thread_id TEXT NOT NULL, user_id TEXT NOT NULL, session_key TEXT NOT NULL,
            session_id TEXT NOT NULL, managed_mode TEXT NOT NULL DEFAULT 'auto',
            linked_at REAL NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY (chat_id, thread_id))""")
        conn.execute("INSERT INTO telegram_dm_topic_bindings VALUES (?, ?, ?, ?, ?, 'auto', 1.0, 1.0)",
                     (CHAT, TOPIC, CHAT, key, old))
    raw_holder(store.persistence)._execute_write(downgrade)
    request = _past_request(home)

    await apply_sessions_reset_request(_runner(store))

    assert not request.exists()
    assert store.persistence.routing.get_topic_binding(chat_id=CHAT, thread_id=TOPIC).session_id \
        == store.peek_session_id(key) != old
    store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_routeless_topic_loses_its_binding_but_the_chat_keeps_topic_mode():
    home = Path(get_hermes_home())
    store = _store(home)
    routing = store.persistence.routing
    routing.enable_topic_mode(chat_id=CHAT, user_id=CHAT, has_topics_enabled=True, allows_users_to_create_topics=True)
    sid = _bound_topic(store)
    store._entries.pop(build_session_key(TOPIC_DM))  # the route was pruned idle; the binding stayed
    store._save_entries()
    request = _past_request(home)

    await apply_sessions_reset_request(_runner(store))

    assert not request.exists()
    assert routing.get_topic_binding(chat_id=CHAT, thread_id=TOPIC) is None
    assert routing.is_topic_mode_enabled(chat_id=CHAT, user_id=CHAT)
    assert session_row(store.persistence, sid)["end_reason"] == "session_reset"
    store.close_all_db_handles()
