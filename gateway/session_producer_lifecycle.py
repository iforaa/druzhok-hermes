"""The adapter processing lifecycle of a producer-admitted turn (relay, webhook: ``admit_producer``).

A chat message an adapter hands to ``handle_message`` is bracketed by
``BasePlatformAdapter._process_message_background``: the typing refresh, ``on_processing_start``,
and ``on_processing_complete`` once its reply was sent. A producer delivery is only committed at
ingress (off the transport reader, acknowledged on the commit) and the authority's drain runs it, so
no adapter task brackets it; neither does one a messaging follow-up sent while its chat was busy
(``dispatch_shared_busy``). The executor does, for those admissions only (any other messaging
admission's own adapter task already brackets it):

- opened when the admission starts executing, not when it commits: a delivery queued behind a
  running turn is acknowledged when it runs, as the in-band queue's are (``run_turn_followup_ack``);
- typing lives as long as execution, so it stops before the reply is sent (#117300 pauses it there);
- the outcome is reported once: an interrupted turn as CANCELLED and a failed one as FAILURE when
  execution ends; a completed one after its settlement, by the reply's send (``deliver_settled``),
  or as FAILURE when settlement dropped the reply (``drop_producer_turn``). A busy follow-up's reply
  is sent by its observer after settlement, so the observer reports it, by that send's result
  (``close_observed_turn``): a failed send never shows success.

A plugin-injected turn (``run_plugin_injection._admit_plugin_injection``) gets an observe-only
bracket: no typing and no adapter hooks (its id is no platform message), only the plugin observer
``on_turn_complete`` with the same outcome, so a plugin learns that the turn it injected ran. Its
SUCCESS needs an executed run: a notice the handler answered instead (the active-session cap, a
drain) reports FAILURE. One cancelled before it started, or whose adapter is gone, reports nothing.
"""
import asyncio
from contextlib import asynccontextmanager

from gateway.platforms.event import ProcessingOutcome


class _Observed:
    """A committed plugin-injected admission not started yet: ``injected`` is ``(plugin id, ref)``."""

    def __init__(self, injected):
        self.injected = injected


def _turns(authority):
    """admission id -> None (committed by a producer, not started), ``_Observed`` (a plugin-injected
    one, not started) or its open ``_Bracket``."""
    turns = getattr(authority, 'producer_turns', None)
    if turns is None:
        turns = authority.producer_turns = {}
    return turns


def mark_producer_admission(authority, event, row):
    """``SessionAuthority._admitted``, in the commit's own tracked task: a producer's freshly queued
    row is the executor's to bracket, and a plugin-injected one its to observe (``_Observed``). A
    re-send of a row already running or settled is not marked."""
    if row['status'] != 'queued':
        return
    if getattr(event, '_producer_delivery', False):
        _turns(authority).setdefault(row['admission_id'], None)
        if getattr(event, '_busy_observed', False):
            _observed(authority).add(row['admission_id'])
            event._observed_turn = (authority, row['admission_id'])
    elif getattr(event, '_injected_by', None):
        _turns(authority).setdefault(row['admission_id'], _Observed(event._injected_by))


def _observed(authority):
    """Admissions whose busy observer sends the reply, and so reports the completed outcome."""
    observed = getattr(authority, 'observed_producer_turns', None)
    if observed is None:
        observed = authority.observed_producer_turns = set()
    return observed


class _Bracket:
    def __init__(self, adapter, event, hooks, observed=False):
        from gateway.platforms.base import _reply_anchor_for_event, _thread_metadata_for_event
        from gateway.platforms.helpers import typing_metadata_for_turn
        self.adapter, self.event, self.hooks, self.observed = adapter, event, hooks, observed
        # The status anchor is this turn's: a message that reaches the chat later must not move it.
        self.metadata = typing_metadata_for_turn(
            adapter, event.source.chat_id, _reply_anchor_for_event(event), _thread_metadata_for_event(event))
        self.stop = asyncio.Event()
        self.typing = None
        self.closed = False

    async def stop_typing(self):
        task, self.typing = self.typing, None
        if task is not None:
            self.stop.set()
            await self.adapter._stop_typing_refresh(self.event.source.chat_id, task, metadata=self.metadata)

    async def close(self, outcome):
        if self.closed:
            return
        self.closed = True
        await self.stop_typing()
        if self.hooks:
            await self.adapter._run_processing_hook('on_processing_complete', self.event, outcome)
        elif self.observed:
            from gateway.platforms.base_processing_hooks import report_turn_complete
            report_turn_complete(self.adapter, self.event, outcome)


async def _open(authority, row, event):
    """The bracket of a producer-admitted row starting to execute, else None: an adapter that
    renders neither typing nor the processing hooks (a webhook) is left alone. A plugin-injected row
    gets an observe-only bracket whenever its adapter is live."""
    turns = _turns(authority)
    if row['admission_id'] not in turns:
        return None
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.profile_scope_prefetch import prefetched_delivery_scopes
    from gateway.run_turn_followup_ack import _followup_processing_hooks_apply
    adapter = authority.runner._adapter_for_source(event.source)
    observed = turns[row['admission_id']]
    if isinstance(observed, _Observed):
        if adapter is None:
            turns.pop(row['admission_id'], None)
            return None
        event._injected_by = observed.injected  # the executed event is rebuilt from the durable row
        bracket = turns[row['admission_id']] = _Bracket(adapter, event, False, observed=True)
        return bracket
    typing = adapter is not None and type(adapter).send_typing is not BasePlatformAdapter.send_typing
    hooks = _followup_processing_hooks_apply(adapter, event)
    if not (typing or hooks):
        turns.pop(row['admission_id'], None)
        return None
    bracket = None
    try:
        async with prefetched_delivery_scopes(adapter, event):  # the activity probe reads no file on the loop
            bracket = turns[row['admission_id']] = _Bracket(adapter, event, hooks)
            if typing:
                # None for a heartbeat or ``typing_indicator: false``, as on the adapter path.
                bracket.typing = adapter._start_typing_refresh(event, bracket.stop, bracket.metadata)
            if hooks:
                await adapter._run_processing_hook('on_processing_start', event)
    except BaseException:
        # Cancelled before ``producer_turn``'s finally exists: release what was opened here.
        if bracket is not None:
            bracket.stop.set()
            if bracket.typing is not None:
                bracket.typing.cancel()
        turns.pop(row['admission_id'], None)
        raise
    return bracket


def _executed_outcome(captured, *, ran_required=False):
    """The outcome settlement will commit (``session_results.prepare_result``), as a hook outcome.
    *ran_required*: no run result means the handler answered with a notice and never ran the turn
    (``session_ingress``), which is no success for a plugin waiting on its injected turn."""
    result = captured.get('terminal_result', captured.get('result'))
    if result is None and ran_required:
        return ProcessingOutcome.FAILURE
    result = result or {}
    if result.get('interrupted'):
        return ProcessingOutcome.CANCELLED
    if result.get('failed') or result.get('error'):
        return ProcessingOutcome.FAILURE
    return ProcessingOutcome.SUCCESS


@asynccontextmanager
async def producer_turn(authority, row, event, captured):
    """Around ``execute_admission``'s run of *row*: ``captured`` is its ``execution_result``."""
    bracket = await _open(authority, row, event)
    if bracket is None:
        yield
        return
    outcome = ProcessingOutcome.FAILURE
    try:
        yield
        outcome = _executed_outcome(captured, ran_required=bracket.observed)
    finally:
        await bracket.stop_typing()
        if outcome is not ProcessingOutcome.SUCCESS:
            await close_producer_turn(authority, row['admission_id'], outcome)


async def close_producer_turn(authority, admission_id, outcome):
    """Report a settled producer turn's outcome (once; a no-op for any other admission)."""
    bracket = _turns(authority).pop(admission_id, None)
    if isinstance(bracket, _Bracket):
        await bracket.close(outcome)


async def close_settled_turn(authority, admission_id):
    """Settled with nothing left for the drain to send: SUCCESS, unless a busy observer still owes
    the send (``close_observed_turn`` reports it then)."""
    if admission_id not in _observed(authority):
        await close_producer_turn(authority, admission_id, ProcessingOutcome.SUCCESS)


async def close_observed_turn(event, delivered):
    """A busy follow-up's observer finished: report its turn by whether the reply was delivered (a
    turn that failed or was cancelled while executing was already reported; this is a no-op then).
    An observer released before its turn started (a pause notice: the row stays queued) gives up
    only the send; the entry stays, so the resumed turn still opens its lifecycle and the drain's
    send reports it."""
    authority, admission_id = getattr(event, '_observed_turn', (None, None))
    if authority is None:
        return
    _observed(authority).discard(admission_id)
    if _turns(authority).get(admission_id) is None:
        return
    await close_producer_turn(
        authority, admission_id, ProcessingOutcome.SUCCESS if delivered else ProcessingOutcome.FAILURE)


def drop_producer_turn(authority, admission_id):
    """The admission settled without its reply (unknown, discarded) or was cancelled before it ran:
    a started turn reports FAILURE, off the caller's path."""
    bracket = _turns(authority).pop(admission_id, None)
    if not isinstance(bracket, _Bracket) or bracket.closed:
        return
    task = asyncio.get_running_loop().create_task(bracket.close(ProcessingOutcome.FAILURE))
    bracket.adapter._background_tasks.add(task)
    task.add_done_callback(bracket.adapter._background_tasks.discard)
