"""Processing lifecycle hooks of ``BasePlatformAdapter``: the default reaction ack and the plugin
observer ``on_turn_complete``.

``on_turn_complete`` fires wherever the adapter's ``on_processing_complete`` fires (a reply sent,
streamed or empty; a failed or cancelled run; a runner-drained follow-up; a session producer), and
for a plugin-injected turn the session authority ran (``session_producer_lifecycle``), once per run
of a turn. It is an observer: queued to its profile's observer thread, which runs each call in its
turn's context and profile scope, never awaited, so a plugin can neither break nor hold up delivery;
failures are logged. A plugin-injected turn names its plugin (``injected_by``) and the ``ref`` the
plugin passed to ``inject_message`` (``injected_ref``).
"""
import contextlib
import contextvars
import logging
import queue
import threading
from typing import Any, Optional

from gateway.platforms.event import MessageEvent, ProcessingOutcome

logger = logging.getLogger(__name__)

TURN_COMPLETE_HOOK = "on_turn_complete"
# Set on the event once this run reported; on_processing_start clears it for a later run of the object.
_REPORTED = "_turn_complete_reported"
# One observer thread per profile delivers that profile's reports in completion order, so two turns of
# a chat never race (a callback still running would make the bounded dispatcher skip the next call),
# no thread piles up per turn, and a hung callback (``hook_callback_timeout: 0``) stalls only its own
# profile, whose backlog is capped.
_BACKLOG_MAX = 1000
_workers: dict[str, tuple[threading.Thread, "queue.SimpleQueue[tuple[contextvars.Context, tuple[Any, ...]]]"]] = {}
_workers_lock = threading.Lock()


async def reaction_ack(adapter: Any, event: MessageEvent, outcome: ProcessingOutcome) -> None:
    """Opt-in reaction ack: with ``_OK_EMOJI``/``_FAIL_EMOJI`` set and ``_add_reaction``/
    ``_remove_reaction`` present, swap the in-progress reaction for the outcome one. Remove-then-add
    is deterministic whether the platform replaces or stacks a sender's reactions. CANCELLED leaves
    it unreacted."""
    if adapter._OK_EMOJI is None and adapter._FAIL_EMOJI is None:
        return
    add: Any = getattr(adapter, "_add_reaction", None)
    remove: Any = getattr(adapter, "_remove_reaction", None)
    enabled = getattr(adapter, "_reactions_enabled", None)
    chat_id = getattr(event.source, "chat_id", None)
    message_id = getattr(event, "message_id", None)
    if (not callable(add) or not callable(remove) or (callable(enabled) and not enabled())
            or not chat_id or not message_id):
        return
    await remove(chat_id, message_id)
    emoji = {ProcessingOutcome.SUCCESS: adapter._OK_EMOJI,
             ProcessingOutcome.FAILURE: adapter._FAIL_EMOJI}.get(outcome)
    if emoji:
        await add(chat_id, message_id, emoji)


def turn_started(event: Any) -> None:
    """A new run of *event* begins: its completion may be reported again."""
    with contextlib.suppress(AttributeError):
        setattr(event, _REPORTED, False)


def _injected(event: MessageEvent) -> tuple[Optional[str], Optional[str]]:
    """``(plugin id, the plugin's ref)`` of a plugin-injected turn, else ``(None, None)``: from the
    adapter path's metadata, or the attribute an authority admission carries
    (``run_plugin_injection._admit_plugin_injection``)."""
    carried = getattr(event, "_injected_by", None)
    if isinstance(carried, tuple):
        return carried
    metadata = getattr(event, "metadata", None) or {}
    if not metadata.get("hermes_plugin_injection"):
        return None, None
    plugin_id, ref = metadata.get("hermes_plugin_id"), metadata.get("hermes_plugin_ref")
    return (plugin_id if isinstance(plugin_id, str) and plugin_id else None,
            ref if isinstance(ref, str) else None)


def _payload(event: MessageEvent, outcome: Any) -> dict[str, Any]:
    source = event.source
    injected_by, injected_ref = _injected(event)
    return {"platform": str(getattr(source.platform, "value", source.platform)), "chat_id": source.chat_id,
            "chat_type": source.chat_type, "user_id": source.user_id,
            "outcome": getattr(outcome, "value", outcome), "injected_by": injected_by,
            "injected_ref": injected_ref if injected_by else None}


def _routed_home(adapter: Any, source: Any) -> Optional[Any]:
    """The home of the profile serving *source* on a multiplexed gateway, else None (the process's)."""
    runner = getattr(adapter, "gateway_runner", None)
    if runner is None or not getattr(getattr(runner, "config", None), "multiplex_profiles", False):
        return None
    return runner._resolve_profile_home_for_source(source)


def report_turn_complete(adapter: Any, event: MessageEvent, outcome: ProcessingOutcome) -> None:
    """Schedule ``on_turn_complete`` for one finished run of *event*, at most once per run; never
    raises, never blocks. A profile whose loaded plugins hold no consumer queues nothing: decided on
    the loop from its loaded plugins alone (a home override, no config or ``.env`` read)."""
    source = getattr(event, "source", None)
    if source is None or getattr(event, _REPORTED, False):
        return
    try:
        setattr(event, _REPORTED, True)
        from hermes_cli.lifecycle import hook_known_unused
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        home = _routed_home(adapter, source)
        token = set_hermes_home_override(home) if home is not None else None
        try:
            if hook_known_unused(TURN_COMPLETE_HOOK):
                return
        finally:
            if token is not None:
                reset_hermes_home_override(token)
        runner = getattr(adapter, "gateway_runner", None)
        _enqueue(str(home or ""), contextvars.copy_context(),
                 getattr(runner, "_profile_scope_for_source", None), source, _payload(event, outcome))
    except Exception:  # health: allow BLE001 -- fail-open observer: a turn never fails on a plugin
        logger.warning("%s dispatch failed", TURN_COMPLETE_HOOK, exc_info=True)


def _enqueue(profile: str, context: contextvars.Context, *item: Any) -> None:
    with _workers_lock:
        worker = _workers.get(profile)
        if worker is None or not worker[0].is_alive():
            backlog: queue.SimpleQueue[tuple[contextvars.Context, tuple[Any, ...]]] = queue.SimpleQueue()
            # health: allow HX012 -- shared by turns of many contexts: each call runs in its own copied context (_drain)
            thread = threading.Thread(target=_drain, args=(backlog,), name="hermes-turn-complete", daemon=True)
            thread.start()
            worker = _workers[profile] = (thread, backlog)
    if worker[1].qsize() >= _BACKLOG_MAX:
        logger.warning("%s backlog full for profile %s (a callback hung?): report dropped",
                       TURN_COMPLETE_HOOK, profile or "launch")
        return
    worker[1].put((context, item))


def _drain(backlog: "queue.SimpleQueue[tuple[contextvars.Context, tuple[Any, ...]]]") -> None:
    while True:
        context, item = backlog.get()
        context.run(_deliver, *item)


def _deliver(scope_for: Any, source: Any, payload: dict[str, Any]) -> None:
    """On the observer thread, in the finished turn's own context: its profile scope with secrets
    (built off the loop), then the plugin callbacks, each bounded by ``plugins.hook_callback_timeout``."""
    from hermes_cli.lifecycle import has_hook, invoke_hook
    try:
        with scope_for(source) if callable(scope_for) else contextlib.nullcontext():
            if has_hook(TURN_COMPLETE_HOOK):
                invoke_hook(TURN_COMPLETE_HOOK, **payload)
    except Exception:  # health: allow BLE001 -- fail-open observer: a turn never fails on a plugin
        logger.warning("%s delivery failed", TURN_COMPLETE_HOOK, exc_info=True)
