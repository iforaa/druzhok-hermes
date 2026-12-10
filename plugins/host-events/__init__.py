"""host-events: a Telegram bot's two-way link to the service that hosts it.

Out: each finished Telegram DM turn (``on_turn_complete``) is reported with
``POST <host>/hooks/turn-complete {"chat_id"}``, fire-and-forget, so the host can send what it held
back until the bot had answered.

In: once the gateway accepts injected turns (``ctx.gateway_injector_ready()``) a worker long-polls
``GET <host>/hooks/events?wait=25`` and injects each event's text as a turn in that DM. ``True`` from
``inject_message`` means only that the turn was scheduled (drain, a full queue or authorization can
still drop it), so each event is injected with its id as ``ref`` and acknowledged
(``POST <host>/hooks/events/ack {"ids"}``) only when the turn reporting that ref back
(``injected_ref``) completes successfully; a failed or never-reported turn leaves it
unacknowledged. An unacknowledged event comes back after the host's lease: one injected under
``REOFFER_SKIP_S`` ago may still be running and is skipped, an older one is injected again (a rare
duplicate reaction beats a lost one), and one whose turn already completed is only acknowledged
again (its first ack was lost).

The host is ``OPENAI_BASE_URL`` without its ``/v1`` suffix, authenticated with ``OPENAI_API_KEY``: the
same endpoint and tenant key the bot's model calls use. Telegram ids are strings on the wire and in
the injected origin, because the gateway's allowlist compares strings.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import httpx

logger = logging.getLogger(__name__)

TURN_COMPLETE_PATH = "/hooks/turn-complete"
EVENTS_PATH = "/hooks/events"
ACK_PATH = "/hooks/events/ack"
POLL_WAIT_S = 25  # the host holds an empty poll this long
POLL_TIMEOUT_S = POLL_WAIT_S + 10
POST_TIMEOUT_S = 3.0
READY_CHECK_S = 2.0  # how often the worker looks for a live gateway
REOFFER_SKIP_S = 180.0  # an event injected this recently may still be running: don't inject it again
BACKOFF_MIN_S, BACKOFF_MAX_S = 5.0, 60.0
EMPTY_POLL_FLOOR_S = 1.0  # an empty answer without retry_after never turns into a tight loop
MEMORY_S = 2 * 3600.0  # the host stops offering an event after 2 h; forget it after that too
MAX_PAUSE_S = 3600.0  # a retry_after past this (or not finite) is a broken answer: back off instead
_HOST_KEYS = ("OPENAI_BASE_URL", "OPENAI_API_KEY")


@contextlib.contextmanager
def _profile_secrets(home: Path) -> Iterator[None]:
    """This profile's secrets on a worker thread. A multiplexed gateway reads no process env, and a
    thread started in ``register()`` holds no turn's scope. The launch profile keeps its env-only
    keys (docker ``-e``, systemd ``Environment=``): its own ``.env`` wins over the env, as for its turns."""
    from agent.secret_scope import (
        build_profile_secret_scope, is_multiplex_active, reset_secret_scope, set_secret_scope,
    )
    from hermes_constants import get_routing_process_hermes_home
    if not is_multiplex_active():
        yield
        return
    scope = build_profile_secret_scope(home)
    if Path(home).resolve() == get_routing_process_hermes_home().resolve():
        scope = {**{k: os.environ[k] for k in _HOST_KEYS if k in os.environ}, **scope}
    # health: allow HX016 -- a plugin may import only the published API (plugin_api.json), which has agent.secret_scope and not hermes_scope
    token = set_secret_scope(scope, profile_home=str(home))
    try:
        yield
    finally:
        reset_secret_scope(token)


def _host() -> Optional[tuple[str, dict[str, str]]]:
    """``(base URL, auth headers)``, or None while either is unset."""
    from agent.secret_scope import get_secret
    base = (get_secret("OPENAI_BASE_URL") or "").strip().rstrip("/").removesuffix("/v1")
    key = (get_secret("OPENAI_API_KEY") or "").strip()
    return (base, {"Authorization": f"Bearer {key}"}) if base and key else None


def _wire_id(value: Any) -> Optional[str]:
    """A Telegram id as the string the gateway compares; ``None`` for anything that is not one."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = str(value).strip()
    return text or None


class HostEvents:
    """One profile's link: the turn-complete reporter, the events worker and the injected-event ledger."""

    def __init__(self, ctx: Any, home: Path, *, client_factory: Callable[[], Any] = httpx.Client,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._ctx = ctx
        self._home = home
        self._client_factory = client_factory
        self._clock = clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._outbox: queue.Queue = queue.Queue()
        self._injected_at: dict[str, float] = {}  # event id -> when it was last injected (turn pending)
        self._completed: dict[str, float] = {}  # event id -> when its turn completed (ack sent)
        self._threads: list[threading.Thread] = []

    # ── lifecycle ─────────────────────────────────────────────────────────────────────────────
    def start(self) -> None:
        from agent.memory_provider import spawn_context_thread
        for target, name in ((self._poll_forever, "host-events-poll"), (self._send_forever, "host-events-send")):
            thread = spawn_context_thread(target, name=name)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        """Unload: inject nothing more; the sender drains what is queued, then ends."""
        self._stop.set()
        self._outbox.put(None)

    # ── out: turn complete + acks ─────────────────────────────────────────────────────────────
    def on_turn_complete(self, platform: str = "", chat_id: Any = None, chat_type: str = "",
                         outcome: str = "", injected_by: Optional[str] = None,
                         injected_ref: Optional[str] = None, **_: Any) -> None:
        """Hook: queue the report and the ack; never does I/O on the hook's thread."""
        chat = _wire_id(chat_id)
        if platform != "telegram" or chat is None:
            return
        if chat_type == "dm":
            self._outbox.put((TURN_COMPLETE_PATH, {"chat_id": chat}))
        if injected_by != self._ctx.plugin_id or not injected_ref:
            return
        with self._lock:
            if injected_ref not in self._injected_at:
                return  # not ours (any more)
            if outcome != "success":
                # The host offers it again; an earlier or later attempt still running may yet succeed.
                return
            del self._injected_at[injected_ref]
            self._completed[injected_ref] = self._clock()
        self._outbox.put((ACK_PATH, {"ids": [injected_ref]}))

    def _send_forever(self) -> None:
        with self._client_factory() as client:
            while True:  # until stop()'s sentinel: acks queued before it are still sent
                job = self._outbox.get()
                if job is None:
                    return
                try:
                    self._post(client, *job)
                except Exception:  # health: allow BLE001 -- worker boundary: one bad job must not end the sender
                    logger.exception("host-events: POST %s failed", job[0])

    def _post(self, client: Any, path: str, body: dict[str, Any]) -> None:
        with _profile_secrets(self._home):
            host = _host()
        if host is None:
            return
        base, headers = host
        try:
            response = client.post(base + path, json=body, headers=headers, timeout=POST_TIMEOUT_S)
            if response.status_code >= 300:
                logger.warning("host-events: POST %s answered %s", path, response.status_code)
        except httpx.HTTPError as exc:
            logger.warning("host-events: POST %s failed: %s", path, exc)

    # ── in: events ────────────────────────────────────────────────────────────────────────────
    def _poll_forever(self) -> None:
        backoff = BACKOFF_MIN_S
        with self._client_factory() as client:
            while not self._stop.is_set():
                if not self._ctx.gateway_injector_ready():
                    self._stop.wait(READY_CHECK_S)
                    continue
                try:
                    pause = self.poll_once(client)
                except Exception:  # health: allow BLE001 -- worker boundary: back off, never end the poller
                    logger.exception("host-events: poll failed")
                    pause = None
                if pause is None:  # the host is unreachable or refused: back off
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, BACKOFF_MAX_S)
                    continue
                backoff = BACKOFF_MIN_S
                if pause:
                    self._stop.wait(pause)  # bounded by MAX_PAUSE_S: Event.wait overflows past TIMEOUT_MAX

    def poll_once(self, client: Any) -> Optional[float]:
        """One long poll: offer each event. Returns the pause before the next poll, ``None`` on a
        connection error, a refusal or a malformed answer."""
        with _profile_secrets(self._home):
            host = _host()
        if host is None:
            return None
        base, headers = host
        try:
            response = client.get(base + EVENTS_PATH, params={"wait": POLL_WAIT_S}, headers=headers,
                                  timeout=POLL_TIMEOUT_S)
        except httpx.HTTPError as exc:
            logger.debug("host-events: poll failed: %s", exc)
            return None
        if response.status_code != 200:
            logger.debug("host-events: poll answered %s", response.status_code)
            return None
        try:
            data = response.json()
        except ValueError:
            return None
        events = data.get("events") if isinstance(data, dict) else None
        if not isinstance(events, list):
            return None
        for event in events:
            if self._stop.is_set():
                return None  # unloaded during the long poll: the host offers these again
            self.offer(event)
        if events:
            return 0.0
        retry_after = data.get("retry_after")
        if isinstance(retry_after, bool) or not isinstance(retry_after, (int, float)) or retry_after <= 0:
            return EMPTY_POLL_FLOOR_S
        pause = float(retry_after)
        return pause if math.isfinite(pause) and pause <= MAX_PAUSE_S else None

    def offer(self, event: Any) -> None:
        """Inject one event unless it may still be running or already ran (then only re-ack it)."""
        if not isinstance(event, dict):
            return
        event_id, chat, text = event.get("id"), _wire_id(event.get("chat_id")), event.get("text")
        if not isinstance(event_id, str) or not event_id or chat is None or not isinstance(text, str) or not text:
            logger.warning("host-events: skipping a malformed event")
            return
        now = self._clock()
        with self._lock:
            self._forget_old(now)
            if event_id in self._completed:  # its turn ran; the first ack was lost
                self._outbox.put((ACK_PATH, {"ids": [event_id]}))
                return
            injected_at = self._injected_at.get(event_id)
            if injected_at is not None and now - injected_at < REOFFER_SKIP_S:
                return
            # Recorded before injecting: the turn can complete before inject_message returns.
            self._injected_at[event_id] = now
        origin = {"platform": "telegram", "chat_id": chat, "chat_type": "dm", "user_id": chat}
        if not self._stop.is_set() and self._ctx.inject_message(text, origin=origin, ref=event_id):
            return
        logger.warning("host-events: the gateway did not take event %s; the host offers it again", event_id)
        with self._lock:
            if self._injected_at.get(event_id) == now:
                if injected_at is None:
                    del self._injected_at[event_id]
                else:
                    self._injected_at[event_id] = injected_at  # an earlier attempt may still be running

    def _forget_old(self, now: float) -> None:
        for event_id in [i for i, t in self._injected_at.items() if now - t >= MEMORY_S]:
            del self._injected_at[event_id]
        for event_id in [i for i, t in self._completed.items() if now - t >= MEMORY_S]:
            del self._completed[event_id]


def register(ctx: Any) -> None:
    from hermes_constants import get_hermes_home
    link = HostEvents(ctx, get_hermes_home())
    ctx.register_hook("on_turn_complete", link.on_turn_complete)
    ctx.on_unload(link.stop)
    link.start()
