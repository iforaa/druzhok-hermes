"""Fork: inbound Telegram polls a person posted, as a text note (same gate/observe path as dice).

A bot never receives the votes on a poll a person posted; it only sees the message that carries
it. Without a handler PTB matched no filter and the poll vanished. Polls the bot sent itself never
come back as messages (Telegram does not echo a bot's own messages).
"""

from __future__ import annotations

from typing import Any

from gateway.platforms.event import MessageType


def poll_note(poll: Any) -> str:
    """``[The user posted a Telegram poll: "<q>" — options: a / b (multiple answers, anonymous)]``."""
    options = " / ".join(str(o.text) for o in poll.options)
    flags = [label for label, on in (
        ("multiple answers", poll.allows_multiple_answers), ("quiz", str(poll.type) == "quiz"),
        ("anonymous", poll.is_anonymous)) if on]
    suffix = f" ({', '.join(flags)})" if flags else ""
    return f'[The user posted a Telegram poll: "{poll.question}" — options: {options}{suffix}]'


async def handle_poll_message(adapter, update, context) -> None:
    msg = adapter._effective_update_message(update)
    poll = getattr(msg, "poll", None) if msg else None
    if poll is None:
        return
    if not adapter._is_user_authorized_from_message(msg):
        adapter._log_blocked_user(msg)
        return
    proceed = adapter._should_process_message(msg)
    if not proceed and not adapter._should_observe_unmentioned_group_message(msg):
        return
    event = adapter._build_message_event(msg, MessageType.TEXT, update_id=update.update_id)
    event.text = poll_note(poll)
    if not proceed:  # observed chatter keeps the note; the message itself has no text to save
        adapter._observe_unmentioned_group_message(msg, MessageType.TEXT, update_id=update.update_id, event=event)
        return
    await adapter.handle_message(adapter._apply_telegram_group_observe_attribution(event))
