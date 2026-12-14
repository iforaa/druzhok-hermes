"""Fork: tool ``telegram_poll`` — target is the current chat/topic, scoped lookups, validation, Telegram only."""
import asyncio
import itertools
import json
from types import SimpleNamespace

import pytest

from tests.gateway.test_telegram_group_gating import _make_adapter


class _Bot:
    id = 999

    def __init__(self, chat):
        self.chat, self.sent, self.stopped = chat, [], []
        self._ids = itertools.count(1)

    async def send_poll(self, **kw):
        self.sent.append(kw)
        n = next(self._ids)
        poll = SimpleNamespace(
            id=f"poll{n}", question=kw["question"], options=[SimpleNamespace(text=o, voter_count=0) for o in kw["options"]],
            total_voter_count=0, is_closed=False, is_anonymous=kw["is_anonymous"], type=kw["type"],
            allows_multiple_answers=kw["allows_multiple_answers"], correct_option_ids=kw["correct_option_ids"])
        # Telegram echoes General-topic sends with no thread id; real topics with theirs.
        thread = kw.get("message_thread_id")
        return SimpleNamespace(message_id=100 + n, poll=poll, chat=self.chat, message_thread_id=thread,
                               is_topic_message=thread is not None)

    async def stop_poll(self, chat_id, message_id):
        self.stopped.append((chat_id, message_id))
        return SimpleNamespace(id="poll1", options=[SimpleNamespace(text="a", voter_count=2),
                                                     SimpleNamespace(text="b", voter_count=1)],
                               total_voter_count=3, is_closed=True)


@pytest.fixture
def live(monkeypatch, tmp_path):
    """A Telegram turn in a forum group; returns (adapter, bot, set_turn)."""
    import plugins.platforms.telegram.telegram_poll_tool as tool
    adapter = _make_adapter()
    adapter._update_receipt_dir = tmp_path
    adapter._bot = bot = _Bot(SimpleNamespace(id=-100, type="supergroup", is_forum=True))
    monkeypatch.setattr(tool, "_live_adapter", lambda *_a, **_k: (None, adapter))

    def set_turn(chat_id="-100", thread_id="1", platform="telegram"):
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", platform)
        monkeypatch.setenv("HERMES_SESSION_CHAT_ID", chat_id)
        monkeypatch.setenv("HERMES_SESSION_THREAD_ID", thread_id or "")

    set_turn()
    return adapter, bot, set_turn


def _call(**args):
    from plugins.platforms.telegram.telegram_poll_tool import handle_telegram_poll
    return json.loads(asyncio.run(handle_telegram_poll(args)))


def test_general_topic_poll_is_sent_without_thread_and_found_from_general(live):
    _adapter, bot, _turn = live
    sent = _call(action="send", question="When?", options=["fri", "sat"])
    assert sent["success"] and sent["poll_id"] == "poll1"
    assert bot.sent[0]["chat_id"] == -100 and bot.sent[0]["message_thread_id"] is None
    assert bot.sent[0]["is_anonymous"] is False and bot.sent[0]["type"] == "regular"
    assert _call(action="list")["polls"][0]["poll_id"] == "poll1"
    assert _call(action="results")["question"] == "When?"
    stopped = _call(action="stop")
    assert stopped["closed"] and stopped["total_voters"] == 3 and bot.stopped == [(-100, 101)]
    assert _call(action="results", poll_id="poll1")["closed"] is True


def test_topic_default_is_the_topics_newest_and_other_topic_or_chat_ids_are_not_found(live):
    _adapter, bot, turn = live
    turn(thread_id="7")
    _call(action="send", question="Topic seven", options=["a", "b"])
    turn(thread_id="8")
    _call(action="send", question="Topic eight", options=["a", "b"])
    assert bot.sent[0]["message_thread_id"] == 7 and bot.sent[1]["message_thread_id"] == 8
    turn(thread_id="7")
    assert _call(action="results")["question"] == "Topic seven"
    assert "not found" in _call(action="results", poll_id="poll2")["error"]
    assert "not found" in _call(action="stop", poll_id="poll2")["error"]
    turn(chat_id="-200", thread_id="7")
    assert "not found" in _call(action="results", poll_id="poll1")["error"]
    assert "not found" in _call(action="stop", poll_id="poll1")["error"]
    assert bot.stopped == []


def test_results_name_voters_per_option(live):
    from plugins.platforms.telegram.telegram_polls import poll_store
    adapter, _bot, _turn = live
    _call(action="send", question="When?", options=["fri", "sat"], multiple=True)
    asyncio.run(poll_store(adapter).apply_answer(SimpleNamespace(
        poll_id="poll1", option_ids=[0, 1], user=SimpleNamespace(id=7, full_name="Vasya", username="vasya"),
        voter_chat=None)))
    res = _call(action="results")
    assert [o["voters"] for o in res["options"]] == [["Vasya (@vasya)"], ["Vasya (@vasya)"]]


@pytest.mark.parametrize(("args", "needle"), [
    ({"options": ["a", "b"]}, "question"),
    ({"question": "q" * 301, "options": ["a", "b"]}, "limit is 300"),
    ({"question": "q", "options": []}, "options"),
    ({"question": "q", "options": [str(i) for i in range(13)]}, "limit is 12"),
    ({"question": "q", "options": ["a", "a"]}, "distinct"),
    ({"question": "q", "options": ["a", " "]}, "empty"),
    ({"question": "q", "options": ["a", "b" * 101]}, "100-character limit"),
    ({"question": "q", "options": ["a", "b"], "quiz_correct_options": [2]}, "indexes"),
])
def test_send_validation_refuses_before_the_api(live, args, needle):
    _adapter, bot, _turn = live
    assert needle in _call(action="send", **args)["error"]
    assert bot.sent == []


def test_quiz_passes_correct_option_ids(live):
    _adapter, bot, _turn = live
    _call(action="send", question="2+2?", options=["3", "4"], quiz_correct_options=[1])
    assert bot.sent[0]["type"] == "quiz" and bot.sent[0]["correct_option_ids"] == [1]


@pytest.mark.parametrize("platform", ["discord", "api_server", ""])
def test_non_telegram_turn_is_refused(live, platform):
    _adapter, bot, turn = live
    turn(platform=platform)
    assert "only inside a Telegram chat" in _call(action="list")["error"]
    assert "only inside a Telegram chat" in _call(action="send", question="q", options=["a", "b"])["error"]
    assert bot.sent == []


def test_toolset_defaults_on_for_telegram_only():
    from plugins.platforms.telegram.telegram_poll_tool import register_poll_tool
    from tools.toolsets import _enabled_plugin_toolsets
    seen = {}
    register_poll_tool(SimpleNamespace(register_tool=lambda **kw: seen.update(kw)))
    scoped = {seen["toolset"]: frozenset(seen["default_platforms"])}
    for platform, on in (("telegram", True), ("cron", False), ("api_server", False), ("discord", False)):
        assert (seen["toolset"] in _enabled_plugin_toolsets({}, platform, [], {seen["toolset"]}, scoped)) is on


def test_poll_store_lives_in_the_adapters_profile_home(live, tmp_path):
    _call(action="send", question="When?", options=["fri", "sat"])
    assert "poll1" in json.loads((tmp_path / "telegram_polls.json").read_text())["polls"]


def test_sent_but_unrecorded_poll_is_reported_not_retried(live, monkeypatch):
    import plugins.platforms.telegram.telegram_polls as polls
    _adapter, bot, _turn = live
    monkeypatch.setattr(polls, "atomic_json_write", lambda *_a, **_k: (_ for _ in ()).throw(OSError("ro")))
    out = _call(action="send", question="When?", options=["fri", "sat"])
    assert out["success"] is True and out["store_error"] and "do not repost" in out["warning"]
    assert len(bot.sent) == 1


def test_lost_send_answer_is_unconfirmed_and_warns_against_reposting(live, monkeypatch):
    import plugins.platforms.telegram.telegram_polls as polls
    _adapter, bot, _turn = live

    async def lost(**_kw):
        raise TimeoutError("read timed out")

    bot.send_poll = lost
    monkeypatch.setattr(polls, "send_error_kind", lambda _e: "lost")
    out = _call(action="send", question="When?", options=["fri", "sat"])
    assert out["success"] is False and out["delivery_unconfirmed"] and "Do not repost" in out["warning"]


def test_send_inside_the_chats_flood_window_is_refused_without_a_request(live):
    adapter, bot, _turn = live

    async def flooded():
        adapter._telegram_send_cooldown_loaded = True
        adapter._telegram_send_cooldown_until = {"-100": asyncio.get_running_loop().time() + 60}
        from plugins.platforms.telegram.telegram_poll_tool import handle_telegram_poll
        return json.loads(await handle_telegram_poll({"action": "send", "question": "q", "options": ["a", "b"]}))

    assert "rate-limits" in asyncio.run(flooded())["error"]
    assert bot.sent == []


def test_routed_turn_uses_the_bot_that_received_it(live, monkeypatch, tmp_path):
    import gateway.run
    import plugins.platforms.telegram.telegram_poll_tool as tool
    _profile_adapter, profile_bot, _turn = live
    receiving = _make_adapter()
    receiving._update_receipt_dir = tmp_path / "receiving"
    receiving._bot = receiving_bot = _Bot(SimpleNamespace(id=-100, type="supergroup", is_forum=True))
    source = SimpleNamespace(chat_id="-100", thread_id="1")
    runner = SimpleNamespace(_gateway_loop=None, _delivery_adapter_for=lambda s: receiving if s is source else None)

    def refused(*_a, **_k):  # the runtime profile's shared-bot route check refuses this chat
        raise PermissionError("no default-bot route")

    monkeypatch.setattr(tool, "_live_adapter", refused)
    monkeypatch.setattr(gateway.run, "_gateway_runner_ref", lambda: runner)
    monkeypatch.setattr(tool, "bound_turn_event", lambda: SimpleNamespace(source=source))
    assert _call(action="send", question="When?", options=["fri", "sat"])["success"]
    assert len(receiving_bot.sent) == 1 and profile_bot.sent == []


@pytest.mark.parametrize("args", [
    {"question": "q", "options": ["a", None]},
    {"question": {"x": 1}, "options": ["a", "b"]},
])
def test_non_text_question_or_options_are_refused(live, args):
    _adapter, bot, _turn = live
    assert "texts" in _call(action="send", **args)["error"] and bot.sent == []


def test_blank_poll_id_is_refused_rather_than_closing_the_newest(live):
    _adapter, bot, _turn = live
    _call(action="send", question="When?", options=["fri", "sat"])
    assert "empty" in _call(action="stop", poll_id="  ")["error"] and bot.stopped == []
