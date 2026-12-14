"""Fork: the Telegram poll store, its update handlers, person-posted poll notes and reply-to-poll notes."""
import asyncio
import json
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_telegram_group_gating import _FakeSessionStore, _group_location_message, _make_adapter


def _poll(poll_id="p1", question="When?", options=("fri", "sat"), counts=None, total=0, closed=False,
          anonymous=False, multiple=False, type_="regular"):
    counts = counts or [0] * len(options)
    return SimpleNamespace(
        id=poll_id, question=question, options=[SimpleNamespace(text=t, voter_count=c) for t, c in zip(options, counts)],
        total_voter_count=total, is_closed=closed, is_anonymous=anonymous, allows_multiple_answers=multiple,
        type=type_, correct_option_ids=None)


def _sent(poll_id="p1", message_id=10, **kw):
    return SimpleNamespace(message_id=message_id, poll=_poll(poll_id, **kw))


def _answer(poll_id="p1", option_ids=(0,), user_id=7, name="Vasya", voter_chat=None):
    user = None if voter_chat else SimpleNamespace(id=user_id, full_name=name, username=None)
    return SimpleNamespace(poll_id=poll_id, option_ids=list(option_ids), user=user, voter_chat=voter_chat)


@pytest.fixture
def store(tmp_path):
    from plugins.platforms.telegram.telegram_polls import TelegramPollStore
    return TelegramPollStore.for_home(tmp_path)


def _on_disk(tmp_path):
    return json.loads((tmp_path / "telegram_polls.json").read_text())["polls"]


# Store

def test_record_and_scoped_lookup(store, tmp_path):
    asyncio.run(store.record_sent("-100", "5", _sent("p1")))
    rec = store.get("-100", "5", "p1")
    assert rec["question"] == "When?" and rec["options"] == ["fri", "sat"] and rec["message_id"] == 10
    assert _on_disk(tmp_path)["p1"]["thread_id"] == "5"
    # Another chat or another topic never sees it, with or without the id.
    assert store.get("-200", "5", "p1") is None
    assert store.get("-100", None, "p1") is None
    assert store.get("-100", "6") is None


def test_unknown_poll_ids_are_ignored_and_never_create_records(store, tmp_path):
    assert asyncio.run(store.apply_poll(_poll("nope", counts=[1, 0], total=1))) is False
    assert asyncio.run(store.apply_answer(_answer("nope"))) is False
    assert not (tmp_path / "telegram_polls.json").exists()


def test_vote_replaced_then_retracted_and_total_kept(store):
    asyncio.run(store.record_sent("-100", None, _sent("p1")))
    asyncio.run(store.apply_answer(_answer(option_ids=[0])))
    asyncio.run(store.apply_answer(_answer(option_ids=[1])))
    asyncio.run(store.apply_answer(_answer(user_id=8, name="Petya", option_ids=[1])))
    asyncio.run(store.apply_poll(_poll(counts=[0, 2], total=2)))
    rec = store.get("-100", None)
    assert rec["votes"]["7"]["option_ids"] == [1] and rec["counts"] == [0, 2] and rec["total_voters"] == 2
    asyncio.run(store.apply_answer(_answer(option_ids=[])))
    assert set(store.get("-100", None)["votes"]) == {"8"}


def test_votes_cast_as_chats_are_keyed_by_each_chat_not_the_shared_placeholder_user(store):
    asyncio.run(store.record_sent("-100", None, _sent("p1")))
    placeholder = SimpleNamespace(id=136817688, full_name="Channel", username="Channel_Bot")
    for chat_id, title, option in ((-300, "News", 0), (-400, "Blog", 1)):
        ans = _answer(voter_chat=SimpleNamespace(id=chat_id, title=title), option_ids=[option])
        ans.user = placeholder  # Telegram fills user on a chat's vote with one shared account
        asyncio.run(store.apply_answer(ans))
    votes = store.get("-100", None)["votes"]
    assert set(votes) == {"chat:-300", "chat:-400"} and votes["chat:-400"]["name"] == "Blog"


def test_prune_keeps_newest_100_and_drops_polls_older_than_90_days(store, monkeypatch):
    import plugins.platforms.telegram.telegram_polls as polls
    clock = [1_000_000_000.0 - 91 * 86400]
    monkeypatch.setattr(polls.time, "time", lambda: clock[0])
    asyncio.run(store.record_sent("-100", None, _sent("old")))
    clock[0] = 1_000_000_000.0 - 101
    for i in range(101):
        clock[0] += 1
        asyncio.run(store.record_sent("-100", None, _sent(f"p{i}")))
    ids = {p["poll_id"] for p in store.list_polls("-100", None)}
    assert len(ids) == 100 and "old" not in ids and "p0" not in ids and "p100" in ids
    assert store.list_polls("-100", None)[0]["poll_id"] == "p100"  # newest first


def test_a_closed_poll_stays_closed_when_an_older_open_snapshot_arrives(store):
    asyncio.run(store.record_sent("-100", None, _sent("p1")))
    asyncio.run(store.apply_poll(_poll(counts=[2, 1], total=3, closed=True)))
    asyncio.run(store.apply_poll(_poll(counts=[1, 1], total=2, closed=False)))
    rec = store.get("-100", None)
    assert rec["closed"] is True and rec["counts"] == [2, 1] and rec["total_voters"] == 3


def test_an_unreadable_store_fails_instead_of_starting_empty(store, tmp_path, monkeypatch):
    asyncio.run(store.record_sent("-100", None, _sent("p1")))
    from plugins.platforms.telegram.telegram_polls import TelegramPollStore
    fresh = TelegramPollStore.for_home(tmp_path)
    real_read = type(fresh._path).read_text
    monkeypatch.setattr(type(fresh._path), "read_text", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("busy")))
    with pytest.raises(PermissionError):
        asyncio.run(fresh.apply_answer(_answer()))
    monkeypatch.setattr(type(fresh._path), "read_text", real_read)
    assert asyncio.run(fresh.apply_answer(_answer())) is True  # retried once readable; p1 survived
    assert set(_on_disk(tmp_path)) == {"p1"}


def test_failed_write_raises_and_keeps_the_previous_state(store, monkeypatch):
    import plugins.platforms.telegram.telegram_polls as polls
    asyncio.run(store.record_sent("-100", None, _sent("p1")))

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(polls, "atomic_json_write", boom)
    with pytest.raises(OSError):
        asyncio.run(store.apply_answer(_answer()))
    assert store.get("-100", None)["votes"] == {}


# Update handlers: store only, never a turn

def _claimed_adapter(tmp_path):
    adapter = _make_adapter()
    adapter._update_receipt_dir = tmp_path
    adapter.handle_message = AsyncMock()
    claim = SimpleNamespace(accepted=False, failed=False)
    adapter._update_admission = ContextVar("claim", default=claim)
    return adapter, claim


def test_vote_update_is_stored_and_accepted_without_a_turn(tmp_path):
    from plugins.platforms.telegram.telegram_polls import handle_poll_answer, handle_poll_update, poll_store
    adapter, claim = _claimed_adapter(tmp_path)
    asyncio.run(poll_store(adapter).record_sent("-100", None, _sent("p1")))
    asyncio.run(handle_poll_answer(adapter, SimpleNamespace(poll_answer=_answer()), None))
    asyncio.run(handle_poll_update(adapter, SimpleNamespace(poll=_poll(counts=[1, 0], total=1)), None))
    assert claim.accepted and not claim.failed
    adapter.handle_message.assert_not_awaited()
    rec = poll_store(adapter).get("-100", None)
    assert rec["votes"]["7"]["option_ids"] == [0] and rec["total_voters"] == 1


def test_vote_update_fails_preparation_when_the_store_cannot_write(tmp_path, monkeypatch):
    import plugins.platforms.telegram.telegram_polls as polls
    adapter, claim = _claimed_adapter(tmp_path)
    asyncio.run(polls.poll_store(adapter).record_sent("-100", None, _sent("p1")))
    monkeypatch.setattr(polls, "atomic_json_write", lambda *_a, **_k: (_ for _ in ()).throw(OSError("ro")))
    asyncio.run(polls.handle_poll_answer(adapter, SimpleNamespace(poll_answer=_answer()), None))
    assert claim.failed and not claim.accepted
    adapter.handle_message.assert_not_awaited()


# A poll a person posted

def _poll_message_update(chat_type="private", **poll_kw):
    msg = _group_location_message()
    msg.location, msg.poll = None, _poll(**poll_kw)
    if chat_type == "private":
        msg.chat = SimpleNamespace(id=111, type="private", title=None, is_forum=False)
    return SimpleNamespace(update_id=4004, message=msg, effective_message=None)


def test_person_posted_poll_reaches_a_dm_turn_as_a_note():
    from plugins.platforms.telegram.telegram_poll_message import handle_poll_message
    adapter = _make_adapter(allow_from=["111"])
    adapter.handle_message = AsyncMock()
    asyncio.run(handle_poll_message(adapter, _poll_message_update(multiple=True, anonymous=True), SimpleNamespace()))
    text = adapter.handle_message.call_args[0][0].text
    assert text == '[The user posted a Telegram poll: "When?" — options: fri / sat (multiple answers, anonymous)]'


def test_observed_group_poll_keeps_its_note_without_a_turn():
    from plugins.platforms.telegram.telegram_poll_message import handle_poll_message
    adapter = _make_adapter(require_mention=True, allowed_chats=["-100"], group_allowed_chats=["-100"],
                            observe_unmentioned_group_messages=True)
    adapter._session_store = store = _FakeSessionStore()
    adapter.handle_message = AsyncMock()
    asyncio.run(handle_poll_message(adapter, _poll_message_update("group", type_="quiz"), SimpleNamespace()))
    adapter.handle_message.assert_not_awaited()
    (_sid, message, _skip_db), = store.messages
    assert message["observed"] is True and 'Telegram poll: "When?"' in message["content"] and "(quiz)" in message["content"]


# A reply to a poll names it

def test_reply_to_a_poll_carries_its_id_and_question():
    adapter = _make_adapter()
    msg = SimpleNamespace(reply_to_message=SimpleNamespace(message_id=10, poll=_poll("5551", question="Где?")),
                          quote=None, chat=SimpleNamespace(id=-100))
    assert adapter._reply_context(msg) == ("10", '[poll 5551: "Где?"]')
