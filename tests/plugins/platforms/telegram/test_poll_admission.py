"""Fork: poll/poll_answer updates through real PTB dispatch and update admission.

A vote the store could not write stays unreceipted (a redelivery is applied), and votes keep their
arrival order even though they carry no chat."""

import asyncio

import pytest

pytest.importorskip("telegram")
from telegram import Update

from tests.plugins.test_telegram_update_admission import connected


def _answer(bot, uid, option_ids):
    return Update.de_json({"update_id": uid, "poll_answer": {
        "poll_id": "p1", "option_ids": option_ids, "option_persistent_ids": [str(i) for i in option_ids],
        "user": {"id": 88, "is_bot": False, "first_name": "Human"}}}, bot)


def _seed(adapter, tmp_path):
    from types import SimpleNamespace
    from plugins.platforms.telegram.telegram_polls import TelegramPollStore
    store = adapter._telegram_poll_store = TelegramPollStore.for_home(tmp_path)
    poll = SimpleNamespace(id="p1", question="When?", options=[SimpleNamespace(text=t, voter_count=0) for t in "ab"],
                           total_voter_count=0, is_closed=False, is_anonymous=False, allows_multiple_answers=False,
                           type="regular", correct_option_ids=None)
    return store, SimpleNamespace(message_id=5, poll=poll)


@pytest.mark.asyncio
async def test_failed_vote_write_is_not_receipted_and_its_redelivery_lands(monkeypatch, tmp_path):
    import plugins.platforms.telegram.telegram_polls as polls
    async with connected(monkeypatch) as (adapter, app, delivered):
        store, sent = _seed(adapter, tmp_path)
        await store.record_sent("42", None, sent)
        with monkeypatch.context() as broken:
            broken.setattr(polls, "atomic_json_write", lambda *_a, **_k: (_ for _ in ()).throw(OSError("ro")))
            await app.process_update(_answer(app.bot, 30, [0]))
        assert store.get("42", None)["votes"] == {}
        await app.process_update(_answer(app.bot, 30, [0]))  # Telegram/druzhok redelivers it
        assert store.get("42", None)["votes"]["88"]["option_ids"] == [0]
        assert not delivered and not adapter._inflight_update_ids


@pytest.mark.asyncio
async def test_concurrent_votes_keep_arrival_order(monkeypatch, tmp_path):
    async with connected(monkeypatch) as (adapter, app, _delivered):
        store, sent = _seed(adapter, tmp_path)
        await store.record_sent("42", None, sent)
        apply, second_done = store.apply_answer, asyncio.Event()

        async def slow_first(answer):
            if list(answer.option_ids) != [0]:
                result = await apply(answer)
                second_done.set()
                return result
            # The first vote holds back until the second has landed. Unordered, the second lands first and
            # the stale first choice overwrites it; in its lane the second cannot start, so this times out.
            try:
                await asyncio.wait_for(second_done.wait(), 0.5)
            except TimeoutError:
                pass
            return await apply(answer)

        monkeypatch.setattr(store, "apply_answer", slow_first)
        first, second = _answer(app.bot, 31, [0]), _answer(app.bot, 32, [1])
        # The update fetcher's path: the processor orders, then the application dispatches.
        await asyncio.gather(app.update_processor.process_update(first, app.process_update(first)),
                             app.update_processor.process_update(second, app.process_update(second)))
        assert store.get("42", None)["votes"]["88"]["option_ids"] == [1]
