"""Fork: the vote store for polls this bot sent (tool ``telegram_poll``, ``telegram_poll_tool.py``).

Telegram tells a bot about its own polls only through chatless updates: ``poll`` (counts, closed)
and ``poll_answer`` (one voter's choice, non-anonymous polls only). Neither names a chat, so each
poll is recorded when the bot sends it, keyed by poll id with the chat and the *routable* thread id
(``_effective_message_thread_id``, the value the session carries: forum General is ``"1"``). An
update for a poll id the store does not hold is ignored and never creates a record: the host
forwards every vote, including ones for polls a previous store or another bot made.

The file is ``telegram_polls.json`` in the adapter's profile home, written with
``utils.atomic_json_write``. Every mutation reads, changes, prunes and writes under one process lock
in a worker thread, and the in-memory copy changes only after the write lands, so a failed write
raises to the caller (the update handler then leaves the update unreceipted) and leaves no half state.
Lookups are scoped to the current turn's chat and topic: a poll id of another chat or topic is
"not found".
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import threading
import time
from pathlib import Path
from types import MethodType
from typing import Any, Awaitable, Callable, Optional

from hermes_constants import mkdir_under_hermes_home
from plugins.platforms.telegram.telegram_flood_window import note_flood
from plugins.platforms.telegram.telegram_ids import normalize_telegram_chat_id
from plugins.platforms.telegram.telegram_send_errors import MAY_HAVE_DELIVERED, send_error_kind
from utils import atomic_json_write

logger = logging.getLogger("plugins.platforms.telegram.adapter")

MAX_POLLS = 100
MAX_AGE_SECONDS = 90 * 24 * 60 * 60
STORE_FILENAME = "telegram_polls.json"


def _thread_key(thread_id: Any) -> Optional[str]:
    return str(thread_id) if thread_id not in (None, "") else None


def _voter(answer: Any) -> Optional[tuple[str, str]]:
    """``(voter_key, display name)``: ``chat:<id>`` for a vote cast as a chat, else the user id. The chat
    comes first: Telegram also fills ``user`` on a chat's vote with one shared placeholder account."""
    chat = getattr(answer, "voter_chat", None)
    if chat is not None and getattr(chat, "id", None) is not None:
        return f"chat:{chat.id}", str(getattr(chat, "title", None) or getattr(chat, "username", None) or chat.id)
    user = getattr(answer, "user", None)
    if user is not None and getattr(user, "id", None) is not None:
        name = getattr(user, "full_name", None) or getattr(user, "first_name", None) or str(user.id)
        username = getattr(user, "username", None)
        return str(user.id), f"{name} (@{username})" if username else str(name)
    return None


def _prune(polls: dict[str, dict], now: float) -> None:
    cutoff = now - MAX_AGE_SECONDS
    for poll_id in [pid for pid, rec in polls.items() if float(rec.get("created_at") or 0) < cutoff]:
        del polls[poll_id]
    if len(polls) > MAX_POLLS:
        newest = sorted(polls, key=lambda pid: float(polls[pid].get("created_at") or 0), reverse=True)
        for poll_id in newest[MAX_POLLS:]:
            del polls[poll_id]


class TelegramPollStore:
    """Polls this bot sent, by poll id; one per adapter (its profile home)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._polls: Optional[dict[str, dict]] = None

    @classmethod
    def for_home(cls, home: Path) -> TelegramPollStore:
        return cls(Path(home) / STORE_FILENAME)

    def _loaded(self) -> dict[str, dict]:
        """The in-memory map, read from disk on first use. Caller holds the lock."""
        if self._polls is not None:
            return self._polls
        try:
            saved = json.loads(self._path.read_text(encoding="utf-8-sig")).get("polls")
        except FileNotFoundError:
            saved = {}
        except (ValueError, AttributeError):  # corrupt content: start over. Any other OSError propagates
            logger.warning("[Telegram] Ignoring corrupt poll store at %s", self._path, exc_info=True)
            saved = {}
        self._polls = {str(k): v for k, v in saved.items() if isinstance(v, dict)} if isinstance(saved, dict) else {}
        return self._polls

    def _commit(self, mutate: Callable[[dict[str, dict], float], bool]) -> bool:
        """Apply ``mutate`` to a copy; write and swap it in when it changed something."""
        with self._lock:
            polls = copy.deepcopy(self._loaded())
            now = time.time()
            if not mutate(polls, now):
                return False
            _prune(polls, now)
            mkdir_under_hermes_home(self._path.parent)
            atomic_json_write(self._path, {"polls": polls}, indent=None)
            self._polls = polls
            return True

    # Writes (gateway loop): each runs its read-modify-write in a worker thread and raises on a failed write.

    async def record_sent(self, chat_id: Any, thread_id: Any, message: Any) -> str:
        """Record the poll in a message the bot just sent; returns its poll id."""
        poll = message.poll
        record = {
            "chat_id": str(chat_id), "thread_id": _thread_key(thread_id), "message_id": message.message_id,
            "question": poll.question, "options": [o.text for o in poll.options],
            "anonymous": bool(poll.is_anonymous), "multiple": bool(poll.allows_multiple_answers),
            "type": str(poll.type), "correct_option_ids": list(getattr(poll, "correct_option_ids", None) or []),
            "closed": bool(poll.is_closed), "counts": [int(o.voter_count) for o in poll.options],
            "total_voters": int(poll.total_voter_count or 0), "votes": {},
        }

        def mutate(polls: dict[str, dict], now: float) -> bool:
            polls[str(poll.id)] = {**record, "created_at": now}
            return True

        await asyncio.to_thread(self._commit, mutate)
        return str(poll.id)

    async def apply_poll(self, poll: Any) -> bool:
        """A ``poll`` update or the Poll ``stopPoll`` returned; False when the id is unknown, or when an
        open snapshot arrives for a poll already closed (closing is final; a stale update must not reopen it)."""

        def mutate(polls: dict[str, dict], _now: float) -> bool:
            rec = polls.get(str(poll.id))
            if rec is None or (rec.get("closed") and not poll.is_closed):
                return False
            rec["counts"] = [int(o.voter_count) for o in poll.options]
            rec["total_voters"] = int(poll.total_voter_count or 0)
            rec["closed"] = bool(poll.is_closed)
            return True

        return await asyncio.to_thread(self._commit, mutate)

    async def apply_answer(self, answer: Any) -> bool:
        """A ``poll_answer`` update: replaces the voter's choice, empty ``option_ids`` retracts it.
        False when the poll id is unknown or the answer names no voter."""
        voter = _voter(answer)

        def mutate(polls: dict[str, dict], now: float) -> bool:
            rec = polls.get(str(answer.poll_id))
            if rec is None or voter is None:
                return False
            key, name = voter
            option_ids = [int(i) for i in (answer.option_ids or ())]
            votes = rec.setdefault("votes", {})
            if option_ids:
                votes[key] = {"name": name, "option_ids": option_ids, "at": now}
            else:
                votes.pop(key, None)
            return True

        return await asyncio.to_thread(self._commit, mutate)

    # Reads: scoped to the current turn's chat and topic.

    def _in_scope(self, rec: dict, chat_id: Any, thread_id: Any) -> bool:
        return rec.get("chat_id") == str(chat_id) and rec.get("thread_id") == _thread_key(thread_id)

    def get(self, chat_id: Any, thread_id: Any, poll_id: Optional[str] = None) -> Optional[dict]:
        """The poll (with ``poll_id``) if it belongs to this chat and topic, else None; without a
        ``poll_id``, the newest poll of this chat and topic."""
        with self._lock:
            polls = self._loaded()
            if poll_id:
                rec = polls.get(str(poll_id))
                found = (str(poll_id), rec) if rec is not None and self._in_scope(rec, chat_id, thread_id) else None
            else:
                scoped = [(pid, r) for pid, r in polls.items() if self._in_scope(r, chat_id, thread_id)]
                found = max(scoped, key=lambda item: float(item[1].get("created_at") or 0), default=None)
            return None if found is None else {"poll_id": found[0], **copy.deepcopy(found[1])}

    def list_polls(self, chat_id: Any, thread_id: Any) -> list[dict]:
        """This chat and topic's polls, newest first."""
        with self._lock:
            scoped = [(pid, r) for pid, r in self._loaded().items() if self._in_scope(r, chat_id, thread_id)]
        scoped.sort(key=lambda item: float(item[1].get("created_at") or 0), reverse=True)
        return [{"poll_id": pid, "message_id": r.get("message_id"), "question": r.get("question"),
                 "closed": bool(r.get("closed"))} for pid, r in scoped]


# Adapter glue: functions over the adapter, kept out of adapter.py (its size may only go down).

def poll_store(adapter: Any) -> TelegramPollStore:
    """The adapter's store, in the profile home it was constructed in (one process serves many)."""
    return adapter.__dict__.setdefault("_telegram_poll_store", TelegramPollStore.for_home(adapter._update_receipt_dir))


async def _settle(adapter: Any, apply: Callable[[], Any], what: str) -> None:
    """Store-only update handlers: never a turn. Accepted once written (or ignored as unknown); a
    failed write leaves the update unreceipted, so a lost vote is not acknowledged as handled."""
    try:
        await apply()
    except Exception:  # health: allow BLE001 -- any store failure must fail the update, not crash PTB
        logger.warning("[Telegram] Failed to store %s update", what, exc_info=True)
        adapter._fail_update_preparation()
        return
    adapter._accept_update()


async def handle_poll_update(adapter: Any, update: Any, _context: Any) -> None:
    await _settle(adapter, lambda: poll_store(adapter).apply_poll(update.poll), "poll")


async def handle_poll_answer(adapter: Any, update: Any, _context: Any) -> None:
    await _settle(adapter, lambda: poll_store(adapter).apply_answer(update.poll_answer), "poll_answer")


def register_poll_handlers(adapter: Any, app: Any, filters: Any, message_handler: Any) -> None:
    from telegram.ext import PollAnswerHandler, PollHandler
    from plugins.platforms.telegram.telegram_poll_message import handle_poll_message
    # Bound to the adapter: update admission treats an adapter-bound callback as core, so the claim
    # settles by _accept_update / _fail_update_preparation. A plain lambda is accepted on entry.
    app.add_handler(PollHandler(MethodType(handle_poll_update, adapter)))
    app.add_handler(PollAnswerHandler(MethodType(handle_poll_answer, adapter)))
    app.add_handler(message_handler(filters.POLL, lambda u, c: handle_poll_message(adapter, u, c)))


class PollFloodWait(Exception):
    """The chat is inside its 429 window: nothing was sent."""


async def _bot_call(adapter: Any, chat_id: Any, make: Callable[[], Awaitable[Any]]) -> Any:
    """One poll API call under the chat's flood window and the text-send wall-clock deadline, like every
    other outbound call; a ``retry_after`` refusal arms the window."""
    # Lazy: adapter.py imports this module while it loads.
    from plugins.platforms.telegram.adapter import _TEXT_SEND_DEADLINE, _await_with_thread_deadline
    if (remaining := adapter._send_flood_cooldown_remaining(chat_id)) is not None:
        raise PollFloodWait(f"Telegram rate-limits this chat; try again in {remaining:.0f}s")
    try:
        return await _await_with_thread_deadline(
            make(), timeout=_TEXT_SEND_DEADLINE, label="telegram-send", dump_on_blocked_loop=False)
    except Exception as exc:
        note_flood(adapter, chat_id, exc)
        raise


async def send_poll(adapter: Any, chat_id: Any, question: str, options: list[str], *, multiple: bool,
                    anonymous: bool, correct_option_ids: Optional[list[int]], thread_id: Any) -> dict:
    """sendPoll into the session's chat/topic and record it. Returns ``{poll_id, message_id}``, plus
    ``store_error`` when the poll went out but could not be recorded; ``{delivery_unconfirmed}`` when
    the request may have reached Telegram with no answer (never resent: it may already be in the chat)."""
    if adapter._bot is None:
        raise RuntimeError("Telegram bot is not connected")
    try:
        message = await _bot_call(adapter, chat_id, lambda: adapter._bot.send_poll(
            chat_id=normalize_telegram_chat_id(chat_id), question=question, options=options,
            is_anonymous=anonymous, type="quiz" if correct_option_ids else "regular",
            allows_multiple_answers=multiple, correct_option_ids=correct_option_ids or None,
            message_thread_id=adapter._message_thread_id_for_send(_thread_key(thread_id))))
    except Exception as exc:
        if send_error_kind(exc) in MAY_HAVE_DELIVERED:
            logger.warning("[Telegram] sendPoll outcome unknown", exc_info=True)
            return {"delivery_unconfirmed": str(exc) or type(exc).__name__}
        raise
    result: dict[str, Any] = {"poll_id": str(message.poll.id), "message_id": message.message_id}
    try:
        await poll_store(adapter).record_sent(chat_id, adapter._effective_message_thread_id(message), message)
    except Exception as exc:  # health: allow BLE001 -- the poll is already in the chat: report, never resend
        logger.warning("[Telegram] Poll %s sent but not recorded", result["poll_id"], exc_info=True)
        result["store_error"] = str(exc)
    return result


async def stop_poll(adapter: Any, chat_id: Any, message_id: int) -> dict:
    """stopPoll, then store the final counts. Returns ``{poll}`` (the closed Poll), plus
    ``store_error`` when the poll closed but the store kept its old state."""
    if adapter._bot is None:
        raise RuntimeError("Telegram bot is not connected")
    poll = await _bot_call(adapter, chat_id, lambda: adapter._bot.stop_poll(
        chat_id=normalize_telegram_chat_id(chat_id), message_id=int(message_id)))
    result: dict[str, Any] = {"poll": poll}
    try:
        await poll_store(adapter).apply_poll(poll)
    except Exception as exc:  # health: allow BLE001 -- the poll is closed either way: report it
        logger.warning("[Telegram] Poll %s stopped but not recorded", poll.id, exc_info=True)
        result["store_error"] = str(exc)
    return result
