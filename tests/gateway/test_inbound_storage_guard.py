"""Incoming-file guard, end to end: a Telegram file -> the host-events plugin asks the host for room ->
the file is downloaded or refused -> the room is given back once native admission captured the file.

The plugin loads through real discovery from the test's temp ``HERMES_HOME``; the host is a stub
async client, never the network.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import hermes_yaml as yaml
import httpx
import pytest

from gateway.config import PlatformConfig
from gateway.session_ingress_media import capture_native_media
from hermes_cli import plugins as plugins_mod
from plugins.platforms.telegram.adapter import TelegramAdapter

MB = 1024 * 1024


class _Response:
    def __init__(self, status_code: int, body=None):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


class _Host:
    """The host's reserve endpoint: records each request, answers ``answer`` (or raises it)."""

    def __init__(self, answer):
        self.answer = answer
        self.posts: list[tuple] = []

    def __call__(self):  # the plugin's async client factory
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, headers=None, timeout=None):
        self.posts.append((url, json, headers, timeout))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def host_events(monkeypatch):
    """The plugin as a bot loads it; its file hooks routed to a link whose HTTP goes to the stub."""
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {
        "enabled": ["host-events"], "entries": {"host-events": {"allow_gateway_injection": True}}}}))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://10.77.0.1:4000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "tenant-key")
    manager = plugins_mod.get_plugin_manager()
    manager.discover_and_load(force=True)
    loaded = manager._plugins["host-events"]
    assert {"pre_media_download", "post_media_download"} <= set(loaded.hooks_registered)
    link = loaded.module.HostEvents(SimpleNamespace(plugin_id="host-events"), home)

    def use_host(answer) -> _Host:
        host = _Host(answer)
        link._async_client_factory = host
        manager._hooks["pre_media_download"] = [link.pre_media_download]
        manager._hooks["post_media_download"] = [link.post_media_download]
        return host

    yield loaded.module, link, use_host
    manager.unload()


@pytest.fixture
def adapter():
    a = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    a.handle_message = AsyncMock()
    a._is_callback_user_authorized = lambda user_id, **_kw: True
    return a


def _document(size: int, data: bytes = b"%PDF-1.7 case documents", fail: bool = False):
    file_obj = AsyncMock()
    file_obj.file_path = "documents/file.pdf"
    file_obj.download_as_bytearray = AsyncMock(
        side_effect=httpx.ReadError("dropped") if fail else None, return_value=bytearray(data))
    doc = MagicMock(file_name="case.pdf", mime_type="application/pdf", file_size=size)
    doc.get_file = AsyncMock(return_value=file_obj)
    return doc


def _update(document):
    msg = MagicMock(message_id=42, text="", caption=None, date=None, photo=None, video=None, video_note=None,
                    audio=None, voice=None, sticker=None, document=document, media_group_id=None,
                    message_thread_id=None)
    msg.chat = MagicMock(id=100, type="private", title=None, full_name="Owner")
    msg.from_user = MagicMock(id=1, full_name="Owner")
    msg.reply_text = AsyncMock()
    return SimpleNamespace(message=msg, effective_message=msg, update_id=7), msg


def _releases(link) -> list:
    jobs = []
    while not link._outbox.empty():
        jobs.append(link._outbox.get_nowait())
    return jobs


@pytest.mark.asyncio
async def test_a_file_the_host_has_no_room_for_is_never_downloaded(host_events, adapter):
    plugin, _link, use_host = host_events
    host = use_host(_Response(200, {"ok": False, "used_kb": 1047552, "limit_kb": 1048576}))
    doc = _document(5 * MB)
    update, msg = _update(doc)

    await adapter._handle_media_message(update, MagicMock())

    assert host.posts == [("http://10.77.0.1:4000" + plugin.RESERVE_PATH, {"bytes": 10 * MB},
                           {"Authorization": "Bearer tenant-key"}, 2.0)]
    doc.get_file.assert_not_awaited()
    msg.reply_text.assert_awaited_once_with(
        "Not enough space for the file: 1 MB free of 1024 MB. Delete files you no longer need, then send it again.")
    event = adapter.handle_message.call_args[0][0]
    assert not event.media_urls
    assert "not saved: the bot's file storage is full (1 MB free of 1024 MB)" in event.text


@pytest.mark.asyncio
async def test_room_is_held_until_native_admission_captured_the_file(host_events, adapter):
    plugin, link, use_host = host_events
    use_host(_Response(200, {"ok": True, "id": "r_kept", "used_kb": 1000, "limit_kb": 1048576}))
    update, _msg = _update(_document(3 * MB))

    await adapter._handle_media_message(update, MagicMock())

    staged = adapter.handle_message.call_args[0][0].media_urls
    assert len(staged) == 1 and Path(staged[0]).is_file()
    assert _releases(link) == []  # the retained copy is not written yet: the room stays held
    capture_native_media(staged)
    assert _releases(link) == [(plugin.RELEASE_PATH, {"id": "r_kept"})]

    use_host(_Response(200, {"ok": True, "id": "r_failed", "used_kb": 1000, "limit_kb": 1048576}))
    update, _msg = _update(_document(3 * MB, fail=True))
    await adapter._handle_media_message(update, MagicMock())
    assert _releases(link) == [(plugin.RELEASE_PATH, {"id": "r_failed"})]  # a failed download gives it back now


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [httpx.ConnectTimeout("slow host"), _Response(503), None],
                         ids=["timeout", "503", "no-host"])
async def test_the_guard_allows_the_file_when_the_host_cannot_answer(host_events, adapter, monkeypatch, answer):
    _plugin, link, use_host = host_events
    host = use_host(answer)
    if answer is None:
        monkeypatch.delenv("OPENAI_BASE_URL")
    doc = _document(3 * MB)
    update, msg = _update(doc)

    await adapter._handle_media_message(update, MagicMock())

    doc.get_file.assert_awaited_once()
    msg.reply_text.assert_not_awaited()
    assert adapter.handle_message.call_args[0][0].media_urls
    assert len(host.posts) == (0 if answer is None else 1)
    assert _releases(link) == []


@pytest.fixture
def hook_calls(monkeypatch):
    """Two plugins on the file hooks (``answers``); every call recorded with the home it was asked in."""
    from hermes_cli import lifecycle
    from hermes_constants import get_hermes_home
    calls: list[tuple] = []
    answers: list = []

    async def ainvoke(name, **kw):
        calls.append((name, str(get_hermes_home()), kw))
        return list(answers)

    def invoke(name, **kw):
        calls.append((name, str(get_hermes_home()), kw))
        return []

    monkeypatch.setattr(lifecycle, "ainvoke_hook", ainvoke)
    monkeypatch.setattr(lifecycle, "invoke_hook", invoke)
    monkeypatch.setattr(lifecycle, "hook_known_unused", lambda name: False)
    return calls, answers


@pytest.mark.asyncio
async def test_room_is_asked_of_and_given_back_to_the_profile_the_file_is_for(hook_calls, tmp_path):
    import contextlib

    from gateway.platforms.base import reserve_inbound_media
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    calls, answers = hook_calls
    answers.append({"ref": "r_b"})

    @contextlib.contextmanager
    def routed():
        token = set_hermes_home_override(str(tmp_path / "profiles" / "b"))
        try:
            yield
        finally:
            reset_hermes_home_override(token)

    room = await reserve_inbound_media(3 * MB, platform="telegram", scope=routed())
    room.release()  # fired outside the routed scope, as capture or a stale sweep may be

    assert [(name, home) for name, home, _ in calls] == [
        ("pre_media_download", str(tmp_path / "profiles" / "b")), ("post_media_download", str(tmp_path / "profiles" / "b"))]


@pytest.mark.asyncio
async def test_a_refusal_gives_back_room_every_other_plugin_granted(hook_calls):
    from gateway.platforms.base import MediaRefused, reserve_inbound_media
    calls, answers = hook_calls
    answers.extend([{"ref": "r_1"}, {"action": "refuse", "free_mb": 1, "limit_mb": 1024}, {"ref": "r_2"}])

    with pytest.raises(MediaRefused):
        await reserve_inbound_media(3 * MB, platform="telegram")

    assert [kw["refs"] for name, _, kw in calls if name == "post_media_download"] == [["r_1", "r_2"]]


@pytest.mark.asyncio
async def test_a_url_over_the_media_cap_is_too_large_not_refused_for_room(hook_calls, monkeypatch):
    from gateway.platforms import base
    from gateway.platforms.base import MediaRefused, read_and_cache_guarded
    calls, answers = hook_calls
    answers.append({"action": "refuse", "free_mb": 1, "limit_mb": 1024})
    monkeypatch.setattr(base, "get_inbound_media_max_bytes", lambda: 10 * MB)
    response = SimpleNamespace(headers={"content-length": str(50 * MB)})

    with pytest.raises(ValueError) as raised:
        await read_and_cache_guarded(response, media_type="document", cache_fn=None, ext=".pdf", inbound=True)

    assert not isinstance(raised.value, MediaRefused)
    assert calls == []


@pytest.mark.asyncio
async def test_a_refused_replied_to_file_leaves_the_agent_a_note(host_events, adapter):
    _plugin, _link, use_host = host_events
    use_host(_Response(200, {"ok": False, "used_kb": 1047552, "limit_kb": 1048576}))
    replied, _ = _update(_document(5 * MB))
    _update_msg, msg = _update(None)
    msg.reply_to_message = replied.message
    event = SimpleNamespace(text="what is in this file?", source=None, media_urls=[], media_types=[])

    await adapter._cache_replied_media(msg, event)

    replied.message.document.get_file.assert_not_awaited()
    assert event.media_urls == []
    assert "replied-to media was not saved: the bot's file storage is full (1 MB free of 1024 MB)" in event.text


def _routed_home(path):
    import contextlib

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    @contextlib.contextmanager
    def scope():
        token = set_hermes_home_override(str(path))
        try:
            yield
        finally:
            reset_hermes_home_override(token)
    return scope()


@pytest.mark.asyncio
async def test_room_never_captured_is_given_back_by_a_later_download(hook_calls, monkeypatch, tmp_path):
    from gateway.platforms import base_storage_guard
    from gateway.platforms.base import reserve_inbound_media
    calls, answers = hook_calls
    answers.append({"ref": "r_lost"})
    room = await reserve_inbound_media(3 * MB, platform="telegram", scope=_routed_home(tmp_path / "b"))
    room.hold(str(tmp_path / "b" / "doc_never_admitted.pdf"))
    await reserve_inbound_media(None, platform="telegram")
    assert [name for name, _, _ in calls] == ["pre_media_download"]  # held, not yet stale

    monkeypatch.setattr(base_storage_guard, "HOLD_MAX_S", -1.0)
    await reserve_inbound_media(None, platform="telegram")

    assert [(name, home, kw.get("refs")) for name, home, kw in calls[1:]] == [
        ("post_media_download", str(tmp_path / "b"), ["r_lost"])]


def test_the_refusal_text_is_the_routed_profiles_own(tmp_path):
    from gateway.platforms.base import MediaRefused
    (tmp_path / "b" / "locales").mkdir(parents=True)
    (tmp_path / "b" / "locales" / "en.yaml").write_text(yaml.safe_dump(
        {"gateway": {"storage_file_refused": "Bot B is full: {free_mb} of {limit_mb} MB left."}}))
    refused = MediaRefused(1, 1024)  # raised in the routed scope, shown later in it

    with _routed_home(tmp_path / "b"):
        assert str(refused) == "Bot B is full: 1 of 1024 MB left."


@pytest.mark.asyncio
async def test_an_outbound_url_image_never_asks_for_room(hook_calls, monkeypatch, tmp_path):
    from gateway.platforms import base
    from gateway.platforms.base import read_and_cache_guarded
    calls, answers = hook_calls
    answers.append({"action": "refuse", "free_mb": 1, "limit_mb": 1024})

    async def body(response, media_type):
        return b"\x89PNG\r\n\x1a\n"
    monkeypatch.setattr(base, "read_httpx_body_with_limit", body)

    path = await read_and_cache_guarded(SimpleNamespace(headers={"content-length": str(MB)}), media_type="image",
                                        cache_fn=lambda data, ext: str(tmp_path / f"out{ext}"), ext=".png", inbound=False)

    assert path == str(tmp_path / "out.png") and calls == []


@pytest.mark.asyncio
async def test_a_host_that_stalls_allows_the_file_within_the_deadline(host_events, adapter, monkeypatch):
    import asyncio
    import time
    plugin, _link, use_host = host_events
    monkeypatch.setattr(plugin, "RESERVE_TIMEOUT_S", 0.2)
    host = use_host(None)

    never = asyncio.Event()

    async def stalled(url, json=None, headers=None, timeout=None):
        await never.wait()  # a host that accepted the connection and never answers
    host.post = stalled
    doc = _document(3 * MB)
    update, msg = _update(doc)

    started = time.monotonic()
    await adapter._handle_media_message(update, MagicMock())

    assert time.monotonic() - started < 1.5  # 0.2 s deadline, not the generic hook timeout
    doc.get_file.assert_awaited_once()
    msg.reply_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_album_is_told_once(host_events, adapter):
    _plugin, _link, use_host = host_events
    use_host(_Response(200, {"ok": False, "used_kb": 1047552, "limit_kb": 1048576}))
    messages = []
    for _ in range(3):
        update, msg = _update(_document(5 * MB))
        msg.media_group_id = "album-1"
        messages.append(msg)
        await adapter._handle_media_message(update, MagicMock())

    assert [m.reply_text.await_count for m in messages] == [1, 0, 0]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,spoken,admitted,released", [
    ({"action": "refuse", "free_mb": 1, "limit_mb": 1024}, "hermes, what is on today", False, False),
    ({"ref": "r_v"}, "hermes, what is on today", True, False),  # held for native capture
    ({"ref": "r_v"}, "just chatting about lunch", False, True),
], ids=["refused-never-fetched", "admitted-holds-room", "not-admitted-gives-back"])
async def test_the_spoken_wake_word_fetch_asks_for_room_first(hook_calls, tmp_path, monkeypatch, answer, spoken,
                                                             admitted, released):
    """A group voice note fetched only to look for a spoken wake word is an inbound file too."""
    from unittest.mock import patch

    from tests.gateway.test_spoken_wake_word_gate import _stt, _telegram, _voice_note
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    calls, answers = hook_calls
    answers.append(answer)
    adapter, msg = _telegram(True), _voice_note()
    fetched = []
    real_get_file = msg.voice.get_file

    async def get_file():
        fetched.append(True)
        return await real_get_file()
    msg.voice.get_file = get_file
    transcribe, _ = _stt(spoken)
    with patch("speech.transcription.transcriber.transcribe_audio", side_effect=transcribe):
        await adapter._handle_media_message(SimpleNamespace(message=msg, update_id=1), SimpleNamespace())

    assert [name for name, _, _ in calls][:1] == ["pre_media_download"]
    assert bool(fetched) is ("ref" in answer)
    assert adapter.handle_message.await_count == (1 if admitted else 0)
    assert any(name == "post_media_download" for name, _, _ in calls) is released
