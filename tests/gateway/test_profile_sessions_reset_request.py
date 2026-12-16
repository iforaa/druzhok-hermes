"""Fork: on a multiplexed gateway every served named profile applies the sessions-reset request in its own
home before its adapters connect, at boot and on a hot serve.

Under multiplex a profile's routes are rows of the LAUNCH home's state.db (launch routing scope, keys in the
profile's namespace) while its session rows and DM-topic bindings are in its own state.db; the reset must
find each where it lives and leave every other profile's conversations alone.
"""
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import AsyncSessionStore, SessionSource, SessionStore, build_session_key
from gateway.sessions_reset_request import (
    REQUEST_FILE, apply_profile_sessions_reset_request, apply_sessions_reset_request,
)
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages

CHAT = "4242"
TOPIC = "77"


def _dm(profile=None, thread=None) -> SessionSource:
    return SessionSource(platform=Platform.TELEGRAM, chat_id=CHAT, chat_type="dm", user_id=CHAT,
                         thread_id=thread, profile=profile)


@pytest.fixture
def shard(tmp_path, monkeypatch):
    """A launch home serving named profiles alpha, beta and main (``profiles/<name>``)."""
    root = tmp_path / "hermes"
    homes = {}
    for name in ("alpha", "beta", "main"):
        home = root / "profiles" / name
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")  # a bare dir is not a profile
        homes[name] = home
    monkeypatch.setenv("HERMES_HOME", str(root))
    config = GatewayConfig(multiplex_profiles=True)
    config._runtime_profile_homes = (("default", root), *homes.items())
    store = SessionStore(sessions_dir=root / "sessions", config=config)
    yield SimpleNamespace(root=root, homes=homes, config=config, store=store)
    store.close_all_db_handles()


def _runner(shard):
    return SimpleNamespace(config=shard.config, session_store=shard.store,
                           async_session_store=AsyncSessionStore(shard.store), _primary_profile_name="default")


def _own(shard, profile):
    """The storage handle on *profile*'s own state.db (the launch home's for the default namespace)."""
    home = shard.homes[profile] if profile else shard.root
    return shard.store._open_persistence_for_active_scope(home=home)


def _routed(shard, profile, thread=None) -> str:
    entry = shard.store.get_or_create_session(_dm(profile, thread))
    seed_messages(_own(shard, profile), entry.session_id, {"role": "user", "content": "the secret word is pear"})
    return entry.session_id


def _key(profile, thread=None) -> str:
    return build_session_key(_dm(profile, thread), profile=profile)


def _request(home: Path) -> Path:
    path = home / REQUEST_FILE
    # Whole seconds, rounded up: everything seeded so far began before the request.
    path.write_text(f"{int(time.time()) + 1}\n", encoding="ascii")
    return path


def _bound_topic(shard, profile) -> str:
    sid = _routed(shard, profile, TOPIC)
    _own(shard, profile).routing.bind_topic(chat_id=CHAT, thread_id=TOPIC, user_id=CHAT, session_key=_key(profile, TOPIC),
                                            session_id=sid, profile_name=profile)
    return sid


@pytest.mark.asyncio
async def test_multiplexed_boot_resets_only_the_profile_that_asked(shard):
    alpha, beta, launch = _routed(shard, "alpha"), _routed(shard, "beta"), _routed(shard, None)
    request = _request(shard.homes["alpha"])

    await apply_sessions_reset_request(_runner(shard))

    assert not request.exists()
    assert session_row(_own(shard, "alpha"), alpha)["end_reason"] == "session_reset"
    assert shard.store.peek_session_id(_key("alpha")) != alpha
    assert shard.store.peek_session_id(_key("beta")) == beta
    assert session_row(_own(shard, "beta"), beta)["ended_at"] is None
    assert shard.store.peek_session_id(_key(None)) == launch
    assert session_row(_own(shard, None), launch)["ended_at"] is None


@pytest.mark.asyncio
async def test_a_request_in_the_launch_home_is_kept_with_a_warning(shard, caplog):
    launch = _routed(shard, None)
    request = _request(shard.root)

    with caplog.at_level(logging.WARNING, logger="gateway.sessions_reset_request"):
        await apply_sessions_reset_request(_runner(shard))

    assert request.exists()
    assert shard.store.peek_session_id(_key(None)) == launch
    assert any("launch home" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_profile_named_main_rotates_its_own_namespace_not_the_default(shard):
    mine, default = _routed(shard, "main"), _routed(shard, None)
    assert _key("main").startswith("agent:main~:")
    request = _request(shard.homes["main"])

    await apply_profile_sessions_reset_request(_runner(shard), "main", shard.homes["main"])

    assert not request.exists()
    assert shard.store.peek_session_id(_key("main")) != mine
    assert session_row(_own(shard, "main"), mine)["end_reason"] == "session_reset"
    assert shard.store.peek_session_id(_key(None)) == default
    assert session_row(_own(shard, None), default)["ended_at"] is None


@pytest.mark.asyncio
async def test_topic_bindings_in_the_profiles_own_state_db_follow_the_reset(shard):
    old = _bound_topic(shard, "alpha")
    request = _request(shard.homes["alpha"])

    await apply_profile_sessions_reset_request(_runner(shard), "alpha", shard.homes["alpha"])

    assert not request.exists()
    now = shard.store.peek_session_id(_key("alpha", TOPIC))
    assert now != old
    binding = _own(shard, "alpha").routing.get_topic_binding(chat_id=CHAT, thread_id=TOPIC, profile_name="alpha")
    assert binding.session_id == now


@pytest.mark.asyncio
async def test_a_topic_binding_left_unfixed_keeps_the_request(shard, monkeypatch):
    old = _bound_topic(shard, "alpha")
    request = _request(shard.homes["alpha"])
    routing = _own(shard, "alpha").routing

    def refuse(**_kwargs):
        raise RuntimeError("disk I/O error")

    monkeypatch.setattr(routing, "bind_topic", refuse)
    await apply_profile_sessions_reset_request(_runner(shard), "alpha", shard.homes["alpha"])

    assert request.exists()
    assert routing.get_topic_binding(chat_id=CHAT, thread_id=TOPIC, profile_name="alpha").session_id == old


@pytest.mark.asyncio
async def test_a_legacy_topic_table_in_the_profile_store_is_prepared_not_a_failure(shard):
    old = _routed(shard, "alpha", TOPIC)
    key = _key("alpha", TOPIC)

    def downgrade(conn):
        conn.execute("DROP TABLE IF EXISTS telegram_dm_topic_bindings")
        conn.execute("""CREATE TABLE telegram_dm_topic_bindings (
            chat_id TEXT NOT NULL, thread_id TEXT NOT NULL, user_id TEXT NOT NULL, session_key TEXT NOT NULL,
            session_id TEXT NOT NULL, managed_mode TEXT NOT NULL DEFAULT 'auto',
            linked_at REAL NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY (chat_id, thread_id))""")
        conn.execute("INSERT INTO telegram_dm_topic_bindings VALUES (?, ?, ?, ?, ?, 'auto', 1.0, 1.0)",
                     (CHAT, TOPIC, CHAT, key, old))
    raw_holder(_own(shard, "alpha"))._execute_write(downgrade)
    request = _request(shard.homes["alpha"])

    await apply_profile_sessions_reset_request(_runner(shard), "alpha", shard.homes["alpha"])

    assert not request.exists()
    assert shard.store.peek_session_id(key) != old
    assert session_row(_own(shard, "alpha"), old)["end_reason"] == "session_reset"


@pytest.mark.asyncio
async def test_no_request_changes_nothing(shard):
    alpha = _routed(shard, "alpha")

    await apply_profile_sessions_reset_request(_runner(shard), "alpha", shard.homes["alpha"])

    assert shard.store.peek_session_id(_key("alpha")) == alpha
    assert session_row(_own(shard, "alpha"), alpha)["ended_at"] is None


@pytest.mark.asyncio
async def test_a_newer_request_written_meanwhile_is_kept(shard, monkeypatch):
    from gateway import sessions_reset_request as module
    alpha = _routed(shard, "alpha")
    request = _request(shard.homes["alpha"])
    rotate = module._rotate_route

    async def rotate_then_newer_request(runner, key, sid):
        await rotate(runner, key, sid)
        request.unlink()
        request.write_text(f"{int(time.time()) + 3600}\n", encoding="ascii")

    monkeypatch.setattr(module, "_rotate_route", rotate_then_newer_request)
    await apply_profile_sessions_reset_request(_runner(shard), "alpha", shard.homes["alpha"])

    assert request.exists()
    assert session_row(_own(shard, "alpha"), alpha)["end_reason"] == "session_reset"


def _serving_runner(shard, started):
    """A multiplexed runner as far as ``_apply_profile_diff`` needs it: no session authorities (the serve
    only grows the reservation) and adapters recorded instead of connected."""
    runner = object.__new__(GatewayRunner)
    runner.config = shard.config
    runner.session_store = shard.store
    runner.session_authorities = None
    runner._running = True
    runner._primary_profile_name = "default"
    runner.adapters, runner._profile_adapters = {}, {}
    runner._profile_failed_platforms, runner._failed_platforms = {}, {}
    runner._agent_cache, runner._agent_cache_lock = {}, None
    runner.pairing_store, runner.pairing_stores = MagicMock(), {}
    runner.session_runtime_descriptor = {"state": "ready", "served_profiles": [], "capabilities": []}
    runner.session_ticket_store = None

    async def _start(name, home, claimed):
        started.append((name, (home / REQUEST_FILE).exists(), shard.store.peek_session_id(_key(name))))
        return 0

    runner._start_one_profile_adapters = _start
    return runner


@pytest.fixture
def _release_reservations():
    from gateway.runtime_ownership import process_ownership
    yield
    for reserved in process_ownership.homes:
        process_ownership.release(reserved)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_release_reservations")
async def test_hot_serve_applies_the_request_before_the_adapters_connect(shard):
    alpha = _routed(shard, "alpha")
    request = _request(shard.homes["alpha"])
    shard.config._runtime_profile_homes = (("default", shard.root),)
    started = []
    runner = _serving_runner(shard, started)

    await runner._apply_profile_changes({}, ["alpha"], [], [], reason="test", live={"alpha": shard.homes["alpha"]})

    assert started and started[0][0] == "alpha"
    _name, file_there, route_then = started[0]
    assert not file_there and route_then != alpha
    assert session_row(_own(shard, "alpha"), alpha)["end_reason"] == "session_reset"
    assert not request.exists()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_release_reservations")
async def test_a_failing_reset_keeps_the_request_and_the_profile_is_still_served(shard, monkeypatch, caplog):
    from gateway import sessions_reset_request as module
    alpha = _routed(shard, "alpha")
    request = _request(shard.homes["alpha"])
    shard.config._runtime_profile_homes = (("default", shard.root),)
    started = []
    runner = _serving_runner(shard, started)

    def broken(*_args):
        raise RuntimeError("state.db is locked")

    monkeypatch.setattr(module, "read_leftovers", broken)
    with caplog.at_level(logging.WARNING, logger="gateway.sessions_reset_request"):
        result = await runner._apply_profile_changes({}, ["alpha"], [], [], reason="test",
                                                     live={"alpha": shard.homes["alpha"]})

    assert "alpha" in result["added"]
    assert [name for name, *_ in started] == ["alpha"]
    assert request.exists()
    assert shard.store.peek_session_id(_key("alpha")) == alpha
    assert any("for profile 'alpha' failed" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_release_reservations")
async def test_hot_serve_resets_before_the_profile_authority_exists(shard, monkeypatch):
    """Nothing of the profile is admitted, recovered or published while its old conversations still route."""
    alpha = _routed(shard, "alpha")
    request = _request(shard.homes["alpha"])
    shard.config._runtime_profile_homes = (("default", shard.root),)
    runner = _serving_runner(shard, [])
    runner.session_authorities = MagicMock()
    runner.session_authorities.for_home.return_value = None
    seen = []

    async def build(_runner, name, home, *, register):
        seen.append(((home / REQUEST_FILE).exists(), shard.store.peek_session_id(_key(name))))
        raise RuntimeError("stop after the authority build was reached")

    monkeypatch.setattr("gateway.run_runtime._build_profile_authority", build)
    await runner._apply_profile_changes({}, ["alpha"], [], [], reason="test", live={"alpha": shard.homes["alpha"]})

    assert seen and seen[0][0] is False and seen[0][1] != alpha
    assert not request.exists()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_release_reservations")
async def test_a_serve_refused_while_an_earlier_authority_still_writes_leaves_the_request(shard, monkeypatch):
    """A turn of the profile's previous authority outlived its Stop: the serve is refused and the reset waits."""
    alpha = _routed(shard, "alpha")
    request = _request(shard.homes["alpha"])
    shard.config._runtime_profile_homes = (("default", shard.root),)
    started = []
    runner = _serving_runner(shard, started)
    runner.session_authorities = MagicMock()
    runner.session_authorities.for_home.return_value = SimpleNamespace(retiring=True)

    async def still_writing(_authority, timeout=None):
        return False

    monkeypatch.setattr("gateway.run_runtime._retire_profile_authority", still_writing)
    result = await runner._apply_profile_changes({}, ["alpha"], [], [], reason="test",
                                                 live={"alpha": shard.homes["alpha"]})

    assert result["parked"] == ["alpha"] and not started
    assert request.exists()
    assert shard.store.peek_session_id(_key("alpha")) == alpha


def _unregister(value):
    member = Platform._value2member_map_.pop(value, None)
    if member is not None:
        Platform._member_map_.pop(member._name_, None)


@pytest.mark.asyncio
async def test_a_route_held_for_a_profile_only_platform_does_not_survive_the_reset(shard):
    """The profile's own catalog platform registers when its adapters start, after the reset: its route is
    held, cannot rotate, and must not come back on the old conversation once the plugin registers."""
    Platform._add_pseudo_member("yuanbao")
    try:
        source = SessionSource(platform=Platform("yuanbao"), chat_id="U1", chat_type="dm", profile="alpha")
        old = shard.store.get_or_create_session(source)
        seed_messages(_own(shard, "alpha"), old.session_id, {"role": "user", "content": "pear"})
        _unregister("yuanbao")
        shard.store.close_all_db_handles()
        shard.store = SessionStore(sessions_dir=shard.root / "sessions", config=shard.config)  # the restart
        assert shard.store.lookup_by_session_key(old.session_key) is None  # held, not live
        request = _request(shard.homes["alpha"])

        await apply_profile_sessions_reset_request(_runner(shard), "alpha", shard.homes["alpha"])

        assert not request.exists()
        assert session_row(_own(shard, "alpha"), old.session_id)["end_reason"] == "session_reset"
        Platform._add_pseudo_member("yuanbao")  # the profile's plugin registers
        assert shard.store.get_or_create_session(source).session_id != old.session_id
    finally:
        _unregister("yuanbao")


@pytest.mark.asyncio
async def test_a_standalone_era_topic_binding_never_rebinds_to_another_namespaces_route(shard):
    """A bot that ran standalone bound its topics under ``agent:main:`` keys in its own state.db; the launch
    bot may route the same key. The profile's reset drops such a binding, never points it at that route."""
    old = _routed(shard, "alpha", TOPIC)
    launch = _routed(shard, None, TOPIC)
    _own(shard, "alpha").routing.bind_topic(chat_id=CHAT, thread_id=TOPIC, user_id=CHAT, session_key=_key(None, TOPIC),
                                            session_id=old, profile_name="default")
    request = _request(shard.homes["alpha"])

    await apply_profile_sessions_reset_request(_runner(shard), "alpha", shard.homes["alpha"])

    assert not request.exists()
    assert _own(shard, "alpha").routing.get_topic_binding(chat_id=CHAT, thread_id=TOPIC, profile_name="default") is None
    assert shard.store.peek_session_id(_key(None, TOPIC)) == launch
    assert session_row(_own(shard, None), launch)["ended_at"] is None
