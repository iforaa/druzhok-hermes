"""``on_turn_complete``: a plugin observer fired wherever the adapter's ``on_processing_complete`` fires,
and for a plugin-injected turn the session authority ran.

A real user plugin, loaded through discovery from a temp ``HERMES_HOME``, appends each call to a JSON
log; the adapter's sends append to the same log, so the order of reply and hook is the order of lines.
The observer runs on its own thread, so each test waits for the hook line.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms import base_processing_hooks
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.run_turn_followup_ack import _run_followup_processing_hook
from gateway.session_producer_lifecycle import close_producer_turn, mark_producer_admission, producer_turn
from gateway.session import SessionSource, build_session_key
from hermes_cli import plugins as plugins_mod
from tests.waiting import wait_until

_PLUGIN = '''import json
from pathlib import Path

from tests.waiting import wait_until

LOG = Path(%r)


def register(ctx):
    def done(**kw):
        kw.pop("telemetry_schema_version", None)
        mode = LOG.with_suffix(".mode")
        mode = mode.read_text() if mode.exists() else ""
        if mode == "raise":
            LOG.with_suffix(".raised").write_text("1")
            raise RuntimeError("plugin blew up")
        if mode == "hang":
            gate = LOG.with_suffix(".gate")
            wait_until(gate.exists, timeout=20, what="the test to open the gate")
        with open(LOG, "a") as out:
            out.write(json.dumps({"kind": "hook", **kw}) + "\\n")
    ctx.register_hook("on_turn_complete", done)
'''


def _append(log: Path, record: dict) -> None:
    with open(log, "a") as out:
        out.write(json.dumps(record) + "\n")


class _Adapter(BasePlatformAdapter):
    def __init__(self, log: Path):
        super().__init__(PlatformConfig(enabled=True, token="x"), Platform.TELEGRAM)
        self.log = log

    def _note(self, kind: str, what: str) -> None:
        _append(self.log, {"kind": kind, "what": what})

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}

    async def send_typing(self, chat_id, metadata=None) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self._note("send", content)
        return SendResult(success=True, message_id="m-out")

    async def send_document(self, chat_id, file_path, caption=None, file_name=None, reply_to=None,
                            metadata=None, **kwargs) -> SendResult:
        self._note("document", Path(file_path).name)
        return SendResult(success=True, message_id="m-doc")

    async def on_processing_start(self, event) -> None:  # a bracketing adapter, as Telegram is
        return None


@pytest.fixture
def home(tmp_path):
    home = Path(os.environ["HERMES_HOME"])
    log = tmp_path / "turns.jsonl"
    plugin = home / "plugins" / "turn-probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(yaml.safe_dump({"name": "turn-probe", "version": "1.0"}))
    (plugin / "__init__.py").write_text(_PLUGIN % str(log))
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["turn-probe"]}}))
    manager = plugins_mod.get_plugin_manager()
    manager.discover_and_load(force=True)
    assert manager._plugins["turn-probe"].error is None
    yield log
    manager.unload()


def _lines(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _event(chat_type: str = "dm") -> MessageEvent:
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="4242", chat_type=chat_type, user_id="4242")
    return MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id="m-in")


async def _run(log: Path, handler) -> _Adapter:
    adapter = _Adapter(log)
    adapter.set_message_handler(handler)
    event = _event()
    await adapter._process_message_background(event, build_session_key(event.source))
    return adapter


_HOOK = {"kind": "hook", "platform": "telegram", "chat_id": "4242", "chat_type": "dm", "user_id": "4242",
         "injected_by": None, "injected_ref": None}
_INJECTED = {"injected_by": "host-events", "injected_ref": "7:1"}


def _scheduled(monkeypatch) -> list:
    """Outcomes as they are scheduled (synchronously), before the observer thread delivers them."""
    reported = []
    payload = base_processing_hooks._payload
    monkeypatch.setattr(base_processing_hooks, "_payload", lambda *a: reported.append(a[1]) or payload(*a))
    return reported


def _authority_row(home, admission_id):
    adapter, event = _Adapter(home), _event()
    event._injected_by = ("host-events", "7:1")
    authority = SimpleNamespace(runner=SimpleNamespace(_adapter_for_source=lambda source: adapter))
    row = {"admission_id": admission_id, "status": "queued"}
    mark_producer_admission(authority, event, row)
    return authority, row, _event()  # the executor runs an event rebuilt from the durable row


def _hooks(log: Path, count: int = 1) -> list[dict]:
    wait_until(lambda: sum(line["kind"] == "hook" for line in _lines(log)) >= count, timeout=20,
               what=f"{count} on_turn_complete line(s)")
    return _lines(log)


@pytest.mark.asyncio
async def test_streamed_reply_fires_once_after_the_stream(home):
    """The runner returns nothing when the stream already sent the reply."""
    async def handler(event):
        _append(home, {"kind": "send", "what": "streamed text"})  # the stream consumer's own send

    await _run(home, handler)

    assert _hooks(home) == [{"kind": "send", "what": "streamed text"}, {**_HOOK, "outcome": "success"}]


@pytest.mark.asyncio
async def test_reply_with_attachments_fires_after_the_attachments(home, tmp_path, monkeypatch):
    root = tmp_path / "media"
    root.mkdir()
    doc = (root / "song.pdf")
    doc.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (root.resolve(),))

    async def handler(event):
        return f"Here it is.\nMEDIA:{doc.resolve()}"

    await _run(home, handler)

    lines = _hooks(home)
    assert [line["kind"] for line in lines] == ["send", "document", "hook"]
    assert lines[-1] == {**_HOOK, "outcome": "success"}


@pytest.mark.asyncio
async def test_empty_reply_fires(home):
    async def handler(event):
        return ""

    await _run(home, handler)

    assert _hooks(home) == [{**_HOOK, "outcome": "success"}]


@pytest.mark.asyncio
async def test_raised_run_fires_failure(home):
    async def handler(event):
        raise RuntimeError("model fell over")

    await _run(home, handler)

    assert [line for line in _hooks(home) if line["kind"] == "hook"] == [{**_HOOK, "outcome": "failure"}]


@pytest.mark.asyncio
async def test_queued_follow_up_fires(home):
    """A follow-up the runner drains in-band fires through ``_run_followup_processing_hook``."""
    await _run_followup_processing_hook(_Adapter(home), _event(), "on_processing_complete",
                                        ProcessingOutcome.SUCCESS)

    assert _hooks(home) == [{**_HOOK, "outcome": "success"}]


@pytest.mark.asyncio
async def test_one_report_per_run_even_when_completion_runs_again(home, monkeypatch):
    """A cancel landing after the success report re-enters ``on_processing_complete``: the observer
    keeps the first outcome. The next run of the same event reports again."""
    reported = _scheduled(monkeypatch)
    adapter, event = _Adapter(home), _event()
    await adapter._run_processing_hook("on_processing_start", event)
    await adapter._run_processing_hook("on_processing_complete", event, ProcessingOutcome.SUCCESS)
    await adapter._run_processing_hook("on_processing_complete", event, ProcessingOutcome.CANCELLED)
    await adapter._run_processing_hook("on_processing_start", event)
    await adapter._run_processing_hook("on_processing_complete", event, ProcessingOutcome.FAILURE)

    assert reported == [ProcessingOutcome.SUCCESS, ProcessingOutcome.FAILURE]
    assert sorted(line["outcome"] for line in _hooks(home, 2)) == ["failure", "success"]


@pytest.mark.asyncio
async def test_a_plugin_injected_turn_the_authority_runs_fires_with_its_plugin_and_ref(home, monkeypatch):
    """Under a session authority an injected turn is an automation row no adapter task brackets; its
    settlement reports it, naming the plugin that injected it and the plugin's ref."""
    reported = _scheduled(monkeypatch)
    authority, row, event = _authority_row(home, "adm-1")
    async with producer_turn(authority, row, event, {"result": {"final_response": "hi"}}):
        pass
    assert reported == []  # a success reports at settlement, after the reply's send
    await close_producer_turn(authority, "adm-1", ProcessingOutcome.SUCCESS)

    assert reported == [ProcessingOutcome.SUCCESS]
    assert _hooks(home) == [{**_HOOK, "outcome": "success", **_INJECTED}]


@pytest.mark.asyncio
async def test_a_failed_injected_turn_the_authority_runs_fires_failure(home):
    authority, row, event = _authority_row(home, "adm-2")
    async with producer_turn(authority, row, event, {"result": {"failed": True}}):
        pass

    assert _hooks(home) == [{**_HOOK, "outcome": "failure", **_INJECTED}]


@pytest.mark.asyncio
async def test_an_injected_turn_answered_with_a_notice_is_no_success(home):
    """The handler can answer without running the turn (the active-session cap, a drain): no run
    result, so the plugin is told it failed and does not take the notice for its turn."""
    authority, row, event = _authority_row(home, "adm-3")
    async with producer_turn(authority, row, event, {}):
        pass
    await close_producer_turn(authority, "adm-3", ProcessingOutcome.SUCCESS)  # settlement sends the notice

    assert [line for line in _hooks(home) if line["kind"] == "hook"] == [{**_HOOK, "outcome": "failure", **_INJECTED}]


@pytest.mark.asyncio
async def test_an_injected_follow_up_reports_on_its_own(home):
    """A plugin-injected message the runner drains in-band carries no platform message to mark, so
    the adapter hooks skip it; the plugin observer still hears its turn, with its ref."""
    event = _event()
    event.message_id = None
    event.metadata = {"hermes_plugin_injection": True, "hermes_plugin_id": "host-events",
                      "hermes_plugin_ref": "7:1"}
    adapter = _Adapter(home)
    await _run_followup_processing_hook(adapter, event, "on_processing_start")
    await _run_followup_processing_hook(adapter, event, "on_processing_complete", ProcessingOutcome.SUCCESS)

    assert _hooks(home) == [{**_HOOK, "outcome": "success", **_INJECTED}]


@pytest.mark.asyncio
async def test_a_raising_plugin_never_reaches_the_turn(home):
    home.with_suffix(".mode").write_text("raise")

    async def handler(event):
        return "answer"

    await _run(home, handler)

    wait_until(home.with_suffix(".raised").exists, timeout=20, what="the plugin to raise")
    assert _lines(home) == [{"kind": "send", "what": "answer"}]


@pytest.mark.asyncio
async def test_a_hung_plugin_never_holds_up_the_adapter(home):
    home.with_suffix(".mode").write_text("hang")

    async def handler(event):
        return "answer"

    await _run(home, handler)  # returns while the callback waits on a gate that stays shut for 20 s

    assert _lines(home) == [{"kind": "send", "what": "answer"}]
    home.with_suffix(".gate").write_text("open")
    assert _hooks(home)[-1] == {**_HOOK, "outcome": "success"}


@pytest.mark.asyncio
async def test_a_follow_up_whose_run_returned_failed_reports_failure_to_the_observer(home):
    """A failed follow-up run returns a ``failed`` result instead of raising; the adapter's reaction
    keeps its success, but a plugin is told the turn failed."""
    from gateway.run_turn_followup_ack import _complete_followup
    event = _event()
    event.metadata = {"hermes_plugin_injection": True, "hermes_plugin_id": "host-events",
                      "hermes_plugin_ref": "7:1"}
    await _complete_followup(_Adapter(home), event, {"final_response": "", "failed": True})

    assert _hooks(home) == [{**_HOOK, "outcome": "failure", **_INJECTED}]
