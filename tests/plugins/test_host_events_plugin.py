"""The bundled ``host-events`` plugin: turn-complete reports, the events long poll, injection, acks.

The plugin loads through real discovery from a temp ``HERMES_HOME``; HTTP goes to a stub client, never
the network.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import httpx
import pytest

from hermes_cli import plugins as plugins_mod
from tests.waiting import wait_until


class _Response:
    def __init__(self, status_code: int = 200, body=None):
        self.status_code, self._body = status_code, body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _Client:
    """Records requests; ``get`` answers from a script of responses (or raises them)."""

    def __init__(self, answers=()):
        self.answers = list(answers)
        self.gets: list[tuple[str, dict, dict]] = []
        self.posts: list[tuple[str, dict, dict]] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, params=None, headers=None, timeout=None):
        self.gets.append((url, params, headers))
        answer = self.answers.pop(0) if self.answers else _Response(200, {"events": [], "retry_after": 30})
        if isinstance(answer, Exception):
            raise answer
        return answer

    def post(self, url, json=None, headers=None, timeout=None):
        self.posts.append((url, json, headers))
        return _Response(204)


class _Ctx:
    plugin_id = "host-events"

    def __init__(self, accept: bool = True):
        self.accept = accept
        self.ready = True
        self.injected: list[tuple[str, dict]] = []
        self.refs: list = []

    def gateway_injector_ready(self):
        return self.ready

    def inject_message(self, content, role="user", *, session_key=None, origin=None, ref=None):
        self.injected.append((content, origin))
        self.refs.append(ref)
        return self.accept


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def plugin(monkeypatch):
    """The plugin module, loaded the way a bot loads it: enabled in config, found by discovery."""
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {
        "enabled": ["host-events"], "entries": {"host-events": {"allow_gateway_injection": True}}}}))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://10.77.0.1:4000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "tenant-key")
    manager = plugins_mod.get_plugin_manager()
    manager.discover_and_load(force=True)
    loaded = manager._plugins["host-events"]
    assert loaded.error is None
    assert "on_turn_complete" in loaded.hooks_registered
    yield loaded.module
    manager.unload()


def _link(plugin, ctx=None, clock=None):
    return plugin.HostEvents(ctx or _Ctx(), _home(), client_factory=_Client, clock=clock or _Clock())


def _home() -> Path:
    return Path(os.environ["HERMES_HOME"])


def _done(link, ref="7:1", chat="4242", outcome="success", injected_by="host-events"):
    link.on_turn_complete(platform="telegram", chat_id=chat, chat_type="dm", outcome=outcome,
                          injected_by=injected_by, injected_ref=ref)


def _outbox(link) -> list:
    jobs = []
    while not link._outbox.empty():
        jobs.append(link._outbox.get_nowait())
    return jobs


def _event(event_id="7:1", chat_id="4242", text="[Событие от сервиса] Песня принята."):
    return {"id": event_id, "chat_id": chat_id, "text": text}


# ── turn complete ─────────────────────────────────────────────────────────────────────────────

def test_a_telegram_dm_turn_is_reported_with_a_string_chat_id(plugin):
    link = _link(plugin)
    link.on_turn_complete(platform="telegram", chat_id=4242, chat_type="dm", outcome="success")
    link.on_turn_complete(platform="telegram", chat_id="-100", chat_type="group", outcome="success")
    link.on_turn_complete(platform="discord", chat_id="9", chat_type="dm", outcome="success")

    assert _outbox(link) == [(plugin.TURN_COMPLETE_PATH, {"chat_id": "4242"})]


def test_the_sender_posts_to_the_host_without_v1_with_the_tenant_key(plugin):
    clients: list[_Client] = []

    def factory():
        clients.append(_Client())
        return clients[-1]

    link = plugin.HostEvents(_Ctx(), _home(), client_factory=factory)
    link._ctx.ready = False  # keep the poller idle
    link.start()
    try:
        link.on_turn_complete(platform="telegram", chat_id="4242", chat_type="dm", outcome="failure")
        wait_until(lambda: any(c.posts for c in clients), timeout=10, what="the turn-complete POST")
    finally:
        link.stop()
    [(url, body, headers)] = [p for c in clients for p in c.posts]
    assert url == "http://10.77.0.1:4000/hooks/turn-complete"
    assert body == {"chat_id": "4242"}
    assert headers == {"Authorization": "Bearer tenant-key"}


# ── injection and acks ────────────────────────────────────────────────────────────────────────

def test_the_injected_origin_holds_only_strings(plugin):
    ctx = _Ctx()
    link = _link(plugin, ctx)
    link.offer(_event(chat_id=4242))

    [(text, origin)] = ctx.injected
    assert text.startswith("[Событие от сервиса]")
    assert origin == {"platform": "telegram", "chat_id": "4242", "chat_type": "dm", "user_id": "4242"}
    assert all(isinstance(value, str) for value in origin.values())


def test_an_event_is_acked_only_after_its_injected_turn_succeeds(plugin):
    ctx = _Ctx()
    link = _link(plugin, ctx)
    link.offer(_event())
    assert ctx.refs == ["7:1"]  # the turn reports the event id back as injected_ref
    assert _outbox(link) == []  # True from inject_message only scheduled the turn

    _done(link, ref=None, injected_by=None)  # the owner's own turn finishing first
    _done(link, ref="9:9")  # another injected turn of ours
    _done(link, injected_by="other-plugin")
    assert [path for path, _ in _outbox(link)] == [plugin.TURN_COMPLETE_PATH] * 3

    _done(link)
    assert _outbox(link) == [(plugin.TURN_COMPLETE_PATH, {"chat_id": "4242"}), (plugin.ACK_PATH, {"ids": ["7:1"]})]

    _done(link)
    assert _outbox(link) == [(plugin.TURN_COMPLETE_PATH, {"chat_id": "4242"})]  # acked once


def test_each_event_is_acked_by_its_own_turn_whatever_the_order(plugin):
    """An injected turn dropped before it ran never reports: a later turn never acks it instead."""
    link = _link(plugin)
    for event_id in ("7:1", "8:2", "9:3"):
        link.offer(_event(event_id))
    _done(link, ref="9:3")
    _done(link, ref="8:2", outcome="failure")  # stays unacked: the host offers it again
    assert [body for path, body in _outbox(link) if path == plugin.ACK_PATH] == [{"ids": ["9:3"]}]


def test_an_event_whose_turn_completes_before_inject_returns_is_acked(plugin):
    class _FastCtx(_Ctx):
        def inject_message(self, content, role="user", *, session_key=None, origin=None, ref=None):
            link.on_turn_complete(platform="telegram", chat_id=origin["chat_id"], chat_type="dm",
                                  outcome="success", injected_by="host-events", injected_ref=ref)
            return True

    link = _link(plugin, _FastCtx())
    link.offer(_event())
    assert (plugin.ACK_PATH, {"ids": ["7:1"]}) in _outbox(link)


def test_a_refused_injection_is_never_acked(plugin):
    link = _link(plugin, _Ctx(accept=False))
    link.offer(_event())
    _done(link)

    assert [path for path, _ in _outbox(link)] == [plugin.TURN_COMPLETE_PATH]


def test_a_reoffer_under_three_minutes_is_skipped_and_injected_again_after(plugin):
    ctx, clock = _Ctx(), _Clock()
    link = _link(plugin, ctx, clock)
    link.offer(_event())
    clock.now += 179
    link.offer(_event())
    assert len(ctx.injected) == 1

    clock.now += 2
    link.offer(_event())
    assert len(ctx.injected) == 2
    _done(link)
    _done(link)  # both runs of the event report; it is acked once
    assert [body for path, body in _outbox(link) if path == plugin.ACK_PATH] == [{"ids": ["7:1"]}]


def test_a_reoffer_of_a_completed_event_is_acked_again_not_injected(plugin):
    ctx = _Ctx()
    link = _link(plugin, ctx)
    link.offer(_event())
    _done(link)
    _outbox(link)

    link.offer(_event())  # the first ack was lost

    assert len(ctx.injected) == 1
    assert _outbox(link) == [(plugin.ACK_PATH, {"ids": ["7:1"]})]


def test_after_unload_nothing_more_is_injected_and_queued_acks_still_go_out(plugin):
    ctx = _Ctx()
    link = _link(plugin, ctx)
    link.offer(_event())
    _done(link)
    link.stop()
    assert link.poll_once(_Client([_Response(200, {"events": [_event("8:2")]})])) is None
    link.offer(_event("9:3"))
    assert ctx.refs == ["7:1"]

    client = _Client()
    link._client_factory = lambda: client
    link._send_forever()  # returns at stop()'s sentinel, after the jobs queued before it
    assert [url.rsplit("/hooks", 1)[1] for url, _, _ in client.posts] == ["/turn-complete", "/events/ack"]


def test_malformed_events_are_skipped(plugin):
    ctx = _Ctx()
    link = _link(plugin, ctx)
    for bad in ({"id": "7:1", "chat_id": None, "text": "x"}, {"id": 7, "chat_id": "1", "text": "x"},
                {"id": "7:1", "chat_id": True, "text": "x"}, {"id": "7:1", "chat_id": "1", "text": ""}, "x"):
        link.offer(bad)
    assert ctx.injected == []


# ── the long poll ─────────────────────────────────────────────────────────────────────────────

def test_a_poll_offers_each_event_and_polls_again_at_once(plugin):
    ctx = _Ctx()
    link = _link(plugin, ctx)
    client = _Client([_Response(200, {"events": [_event("7:1"), _event("8:2", text="другое")]})])

    assert link.poll_once(client) == 0.0
    [(url, params, headers)] = client.gets
    assert url == "http://10.77.0.1:4000/hooks/events"
    assert params == {"wait": 25}
    assert headers == {"Authorization": "Bearer tenant-key"}
    assert [text for text, _ in ctx.injected] == ["[Событие от сервиса] Песня принята.", "другое"]


@pytest.mark.parametrize("answer, pause", [
    (_Response(200, {"events": [], "retry_after": 30}), 30.0),
    (_Response(200, {"events": []}), 1.0),
    (_Response(200, {"events": [], "retry_after": 10**20}), None),  # Event.wait would overflow: back off
    (_Response(200, {"events": [], "retry_after": float("inf")}), None),
    (_Response(404, None), None),
    (_Response(200, ValueError("not json")), None),
    (_Response(200, {"nope": 1}), None),
    (httpx.ConnectError("refused"), None),
])
def test_a_poll_pauses_per_answer(plugin, answer, pause):
    assert _link(plugin).poll_once(_Client([answer])) == pause


def test_without_a_host_configured_nothing_is_polled(plugin, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL")
    client = _Client()
    assert _link(plugin).poll_once(client) is None
    assert client.gets == []


def test_the_poller_waits_for_the_gateway_injector(plugin):
    clients: list[_Client] = []

    def factory():
        clients.append(_Client())
        return clients[-1]

    ctx = _Ctx()
    ctx.ready = False
    link = plugin.HostEvents(ctx, _home(), client_factory=factory)
    link.start()
    try:
        wait_until(lambda: len(clients) == 2, timeout=10, what="both workers to open a client")
        assert not any(c.gets for c in clients)
        ctx.ready = True
        wait_until(lambda: any(c.gets for c in clients), timeout=10, what="the first poll")
    finally:
        link.stop()


def test_gateway_injector_ready_reads_the_managers_injector(plugin):
    manager = plugins_mod.get_plugin_manager()
    ctx = plugins_mod.PluginContext(manager._plugins["host-events"].manifest, manager)
    owner = SimpleNamespace()
    assert ctx.gateway_injector_ready() is False
    manager.set_gateway_message_injector(owner, lambda **kw: True)
    try:
        assert ctx.gateway_injector_ready() is True
    finally:
        manager.clear_gateway_message_injector(owner)
    assert ctx.gateway_injector_ready() is False


def test_under_multiplexing_the_worker_reads_its_own_profiles_secrets(plugin, monkeypatch):
    """A multiplexed gateway never falls back to the process env: the worker binds this profile's."""
    from agent.secret_scope import reset_multiplex_context, set_multiplex_context
    (_home() / ".env").write_text("OPENAI_BASE_URL=http://10.77.0.9:4000/v1\nOPENAI_API_KEY=profile-key\n")
    client = _Client()
    token = set_multiplex_context(True)
    try:
        _link(plugin).poll_once(client)
    finally:
        reset_multiplex_context(token)
    [(url, _params, headers)] = client.gets
    assert url == "http://10.77.0.9:4000/hooks/events"
    assert headers == {"Authorization": "Bearer profile-key"}


def test_under_multiplexing_the_launch_profile_keeps_its_env_only_keys(plugin, monkeypatch):
    """docker ``-e`` / systemd ``Environment=`` keys have no file: the launch profile still reaches its host."""
    from agent.secret_scope import reset_multiplex_context, set_multiplex_context
    monkeypatch.setattr("hermes_constants.get_routing_process_hermes_home", _home)
    client = _Client()
    token = set_multiplex_context(True)
    try:
        _link(plugin).poll_once(client)
    finally:
        reset_multiplex_context(token)
    [(url, _params, headers)] = client.gets
    assert url == "http://10.77.0.1:4000/hooks/events"
    assert headers == {"Authorization": "Bearer tenant-key"}


def test_a_retry_that_succeeds_is_acked_though_the_first_attempt_failed(plugin):
    """A turn ran past the re-offer window: the event was injected again; the first attempt's failure
    must not erase the ledger slot the second attempt's success acks through."""
    ctx, clock = _Ctx(), _Clock()
    link = _link(plugin, ctx, clock)
    link.offer(_event())
    clock.now += 181
    link.offer(_event())
    _done(link, outcome="failure")
    _done(link)
    assert [body for path, body in _outbox(link) if path == plugin.ACK_PATH] == [{"ids": ["7:1"]}]
