"""Fork: tool ``telegram_poll`` — post a native poll, read its votes, close it, list this chat's polls.

The toolset ``telegram_polls`` defaults on for Telegram only (``default_platforms``), so cron, API and
app turns don't get it. The target is always the current turn's chat and topic from the session
context, never an argument: every action is scoped to it, and a poll id of another chat or topic is
"not found". Votes come from the poll store (``telegram_polls.py``), fed by ``poll`` / ``poll_answer``
updates; ``results`` makes no API call. Sends and stops run on the gateway loop through the live
adapter, the way ``send_message`` does.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from gateway.config import Platform
from gateway.outbound.send import _dispatch_on_gateway_loop
from gateway.outbound.senders import _live_adapter
from gateway.session_context import bound_turn_event, get_session_env
from plugins.platforms.telegram.telegram_polls import PollFloodWait, poll_store, send_poll, stop_poll
from tools.registry import tool_error, tool_result

logger = logging.getLogger("plugins.platforms.telegram.adapter")

TOOL_NAME = "telegram_poll"
TOOLSET = "telegram_polls"
MAX_QUESTION = 300
MAX_OPTION = 100
MAX_OPTIONS = 12

DESCRIPTION = (
    "Native Telegram polls in the current chat or topic (never another chat). "
    "send: post a poll (question, options; multiple for several answers; quiz_correct_options makes it a quiz). "
    "Polls are public by default so votes can be read; set anonymous only when the person asks for an "
    "anonymous poll. results: votes of a poll you posted here (default: the newest). Call it before saying "
    "who voted or how a poll stands, and never invent votes; anonymous polls have counts only. "
    "stop: close a poll you posted. list: your polls in this chat/topic. A reply note like "
    "[poll <id>: \"...\"] names the poll: pass that id as poll_id. Votes on polls people posted are not visible."
)

SCHEMA = {
    "name": TOOL_NAME,
    "description": DESCRIPTION,
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["send", "results", "stop", "list"]},
            "question": {"type": "string", "description": f"send: the question, up to {MAX_QUESTION} characters."},
            "options": {"type": "array", "items": {"type": "string"},
                        "description": f"send: 1-{MAX_OPTIONS} distinct answers, up to {MAX_OPTION} characters each."},
            "multiple": {"type": "boolean", "description": "send: allow several answers. Default false."},
            "anonymous": {"type": "boolean",
                          "description": "send: hide who voted. Default false; true only when asked for."},
            "quiz_correct_options": {"type": "array", "items": {"type": "integer"},
                                     "description": "send: 0-based indexes of the correct answers; makes a quiz."},
            "poll_id": {"type": "string", "description": "results/stop: the poll; default the newest here."},
        },
        "required": ["action"],
    },
}


class PollToolError(Exception):
    """A refusal the model should read as the tool's answer."""


def _target() -> tuple[str, Optional[str]]:
    """The current turn's Telegram chat and routable topic, or a refusal."""
    platform = get_session_env("HERMES_SESSION_PLATFORM", "").strip().lower()
    chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "").strip()
    if platform != Platform.TELEGRAM.value or not chat_id:
        raise PollToolError("polls work only inside a Telegram chat")
    return chat_id, get_session_env("HERMES_SESSION_THREAD_ID", "").strip() or None


def _adapter(chat_id: str, thread_id: Optional[str]) -> tuple[Any, Any]:
    """``(runner, adapter)`` of the bot that received this turn, resolved from the bound turn's source:
    a routed turn runs under another profile, whose own (or borrowed) bot is not in this conversation.
    Without a turn event, the profile's bot under the shared-bot route check."""
    source = getattr(bound_turn_event(), "source", None)
    if source is None:
        try:
            runner, adapter = _live_adapter(Platform.TELEGRAM, chat_id, thread_id,
                                            lookup_failed_warning="telegram_poll: live adapter lookup failed")
        except PermissionError as exc:  # SharedBotTargetRefused
            raise PollToolError(str(exc)) from exc
    else:
        if str(source.chat_id) != chat_id or (str(source.thread_id) if source.thread_id else None) != thread_id:
            raise PollToolError("this turn's chat does not match the session target")
        # Looked up per call: the runner reference is installed when the gateway starts.
        from gateway.run import _gateway_runner_ref
        runner = _gateway_runner_ref()
        adapter = runner._delivery_adapter_for(source) if runner is not None else None
    if adapter is None or getattr(adapter, "_bot", None) is None:
        raise PollToolError("the Telegram connection is not live in this process")
    return runner, adapter


def _validated_send(args: dict) -> dict:
    """Send arguments checked before any API call: refuse naming the limit, never cut."""
    question, raw = args.get("question"), args.get("options")
    if not isinstance(question, str) or not isinstance(raw, list) or not all(isinstance(o, str) for o in raw):
        raise PollToolError("send needs a question (text) and options (a list of texts)")
    question = question.strip()
    if not question:
        raise PollToolError("send needs a question")
    if len(question) > MAX_QUESTION:
        raise PollToolError(f"question is {len(question)} characters; the limit is {MAX_QUESTION}")
    options = [o.strip() for o in raw]
    if not options:
        raise PollToolError("send needs options: a list of answers")
    if len(options) > MAX_OPTIONS:
        raise PollToolError(f"{len(options)} options; the limit is {MAX_OPTIONS}")
    if any(not o for o in options):
        raise PollToolError("options must not be empty")
    if too_long := [o for o in options if len(o) > MAX_OPTION]:
        raise PollToolError(f"option {too_long[0][:40]!r}... is over the {MAX_OPTION}-character limit")
    if len(set(options)) != len(options):
        raise PollToolError("options must be distinct")
    correct = args.get("quiz_correct_options") or []
    if not isinstance(correct, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in correct):
        raise PollToolError("quiz_correct_options must be a list of option indexes")
    if any(not 0 <= i < len(options) for i in correct) or len(set(correct)) != len(correct):
        raise PollToolError(f"quiz_correct_options must be distinct indexes from 0 to {len(options) - 1}")
    return {"question": question, "options": options, "multiple": bool(args.get("multiple")),
            "anonymous": bool(args.get("anonymous")), "correct_option_ids": sorted(correct) or None}


def _results(rec: dict) -> dict:
    voters: dict[int, list[str]] = {}
    for vote in (rec.get("votes") or {}).values():
        for i in vote.get("option_ids") or ():
            voters.setdefault(int(i), []).append(str(vote.get("name")))
    counts = rec.get("counts") or []
    options = []
    for i, text in enumerate(rec.get("options") or []):
        entry: dict[str, Any] = {"index": i, "text": text, "votes": counts[i] if i < len(counts) else 0}
        if not rec.get("anonymous"):
            entry["voters"] = voters.get(i, [])
        options.append(entry)
    out = {"poll_id": rec["poll_id"], "question": rec.get("question"), "closed": bool(rec.get("closed")),
           "anonymous": bool(rec.get("anonymous")), "multiple": bool(rec.get("multiple")),
           "type": rec.get("type"), "total_voters": rec.get("total_voters", 0), "options": options}
    if rec.get("correct_option_ids"):
        out["correct_option_ids"] = rec["correct_option_ids"]
    return out


def _find(adapter: Any, chat_id: str, thread_id: Optional[str], poll_id: Any) -> dict:
    """The named poll, or the newest here when no poll_id was given; a blank id is refused, never the newest."""
    if poll_id is not None:
        poll_id = str(poll_id).strip()
        if not poll_id:
            raise PollToolError("poll_id is empty; leave it out to use the newest poll here")
    rec = poll_store(adapter).get(chat_id, thread_id, poll_id)
    if rec is None:
        raise PollToolError(f"poll {poll_id} not found in this chat" if poll_id else "no poll of yours in this chat")
    return rec


async def _send(args: dict, chat_id: str, thread_id: Optional[str]) -> dict:
    params = _validated_send(args)
    runner, adapter = _adapter(chat_id, thread_id)
    sent = await _dispatch_on_gateway_loop(
        runner, lambda: send_poll(adapter, chat_id, thread_id=thread_id, **params), "telegram_poll: failed to schedule send")
    if "error" in sent:
        return sent
    if "delivery_unconfirmed" in sent:
        return {"success": False, "delivery_unconfirmed": sent["delivery_unconfirmed"],
                "warning": "Telegram did not answer; the poll may already be in the chat. Do not repost it: "
                           "ask the person whether it appeared"}
    out = {"success": True, **sent}
    if "store_error" in sent:
        out["warning"] = "the poll was posted but could not be saved, so its votes cannot be read; do not repost it"
    return out


async def _stop(args: dict, chat_id: str, thread_id: Optional[str]) -> dict:
    runner, adapter = _adapter(chat_id, thread_id)
    rec = _find(adapter, chat_id, thread_id, args.get("poll_id"))
    if rec.get("closed"):
        raise PollToolError(f"poll {rec['poll_id']} is already closed")
    stopped = await _dispatch_on_gateway_loop(
        runner, lambda: stop_poll(adapter, chat_id, rec["message_id"]), "telegram_poll: failed to schedule stop")
    if "error" in stopped:
        return stopped
    if "store_error" not in stopped:  # re-read: votes that landed while stopPoll was in flight
        rec = poll_store(adapter).get(chat_id, thread_id, rec["poll_id"]) or rec
    else:
        poll = stopped["poll"]
        rec.update(closed=True, counts=[int(o.voter_count) for o in poll.options],
                   total_voters=int(poll.total_voter_count or 0))
    out = {"success": True, **_results(rec)}
    if "store_error" in stopped:
        out["warning"] = "the poll is closed but its final state could not be saved"
    return out


async def _list(_args: dict, chat_id: str, thread_id: Optional[str]) -> dict:
    _runner, adapter = _adapter(chat_id, thread_id)
    return {"polls": poll_store(adapter).list_polls(chat_id, thread_id)}


async def _read_results(args: dict, chat_id: str, thread_id: Optional[str]) -> dict:
    _runner, adapter = _adapter(chat_id, thread_id)
    return _results(_find(adapter, chat_id, thread_id, args.get("poll_id")))


_ACTIONS = {"send": _send, "results": _read_results, "stop": _stop, "list": _list}


async def handle_telegram_poll(args: dict, **_kw: Any) -> str:
    action = str(args.get("action") or "").strip().lower()
    run = _ACTIONS.get(action)
    if run is None:
        return tool_error(f"action must be one of: {', '.join(_ACTIONS)}")
    try:
        chat_id, thread_id = _target()
        return tool_result(await run(args, chat_id, thread_id))
    except (PollToolError, PollFloodWait) as exc:
        return tool_error(str(exc))
    except Exception as exc:  # health: allow BLE001 -- Telegram API failures reach the model as the tool's error
        logger.warning("[Telegram] telegram_poll %s failed", action, exc_info=True)
        return tool_error(f"Telegram {action} failed: {exc}")


def register_poll_tool(ctx: Any) -> None:
    ctx.register_tool(name=TOOL_NAME, toolset=TOOLSET, schema=SCHEMA, handler=handle_telegram_poll,
                      is_async=True, description=DESCRIPTION, emoji="\U0001F4CA",
                      default_platforms=("telegram",))
