"""Inbound Telegram media downloads that ask the bot's host for room first, and the refusal.

Every download of a photo, document, voice, audio or video (not stickers) is wrapped in
``reserve_inbound_media`` (the incoming-file guard, ``gateway.platforms.base_storage_guard``) with the
update's ``file_size``, asked of the profile the update is routed to; the cached path is then held
until native admission captures it. A refusal raises ``MediaRefused`` before any byte is downloaded.
For the user's own file the adapter's failure path hands it to :func:`surface_storage_refusal`, which
sends the host's text instead of the retry notice (once per album) and leaves the agent a note;
replied-to and observed group media only leave the agent a note.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

from gateway.platforms.base import MediaRefused, reserve_inbound_media

logger = logging.getLogger(__name__)

_REFUSED_ALBUMS_KEPT = 32  # album ids already told about a refusal (one notice per album)


def room_for(adapter: Any, event: Any, size: Any):
    """``reserve_inbound_media`` for a file of *event*, asked of the profile the event is routed to."""
    return reserve_inbound_media(size, platform="telegram", scope=adapter._media_delivery_scope(getattr(event, "source", None)))


async def download_observed_media(adapter: Any, msg: Any, what: str, event: Any = None, captured: bool = True):
    """Download ``msg``'s attachment into the media cache (bounded by ``_max_doc_bytes``). Returns ``(status, cached)``:
    ``"none"``, ``"oversized"`` (cached = raw file_size), ``"failed"``, ``"unreadable"`` or ``"ok"``. A storage
    refusal is ``"failed"`` with a note on *event* so the agent knows the file was not saved. Room is held for
    native capture only when *captured* (the event is dispatched); an observed group file gives it back here."""
    from gateway.platforms.base import cache_media_bytes_async
    from plugins.platforms.telegram.adapter import _redact_telegram_error_text
    source, filename, mime, kind = adapter._observed_media_source(msg)
    if source is None:
        return "none", None
    file_size = getattr(source, "file_size", None)
    if not (0 < adapter._int_or_zero(file_size) <= getattr(adapter, "_max_doc_bytes", 20 * 1024 * 1024)):
        return "oversized", file_size
    try:
        async with await room_for(adapter, event, file_size) as room:
            file_obj = await source.get_file()
            data = bytes(await file_obj.download_as_bytearray())
            if not filename:
                filename = os.path.basename(getattr(file_obj, "file_path", "") or "")
            cached = await cache_media_bytes_async(data, filename=filename, mime_type=mime, default_kind=kind)
            if cached is not None and captured:
                room.hold(cached.path)
    except MediaRefused as refused:
        logger.info("[Telegram] Not caching %s: the bot's file storage is full", what)
        if event is not None:
            event.text = adapter._append_observed_note(event.text, (
                f"[The {what} was not saved: the bot's file storage is full "
                f"({refused.free_mb} MB free of {refused.limit_mb} MB).]"))
        return "failed", None
    except Exception as exc:
        logger.warning("[Telegram] Failed to cache %s: %s", what, _redact_telegram_error_text(exc), exc_info=True)
        return "failed", None
    if cached is None:
        return "unreadable", None
    return "ok", cached


async def cache_inbound_av(adapter: Any, msg: Any, event: Any, source: Any, label: str, kind: str, ext: str, mime: str) -> None:
    """Download a voice/audio/video attachment into the local cache. An oversized one only gets a note:
    the caller's tail dispatches the event, so an album item still joins its album's turn."""
    from gateway.platforms.base import SUPPORTED_VIDEO_TYPES, cache_audio_from_bytes_async, cache_video_from_bytes_async
    from plugins.platforms.telegram.adapter import _redact_telegram_error_text
    try:
        name = getattr(source, "file_name", None)
        allowed, note = adapter._telegram_media_size_allowed(source, f"{label} '{name}'" if isinstance(name, str) and name else label)
        if not allowed:
            adapter._note_instead_of_media(event, note or "")
            logger.info("[Telegram] Skipped oversized user %s (size=%s)", kind, getattr(source, "file_size", None))
            return
        async with await room_for(adapter, event, getattr(source, "file_size", None)) as room:
            file_obj = await source.get_file()
            data = await file_obj.download_as_bytearray()
            if kind == "video":
                ext = adapter._ext_from_path(getattr(file_obj, "file_path", None), SUPPORTED_VIDEO_TYPES, ext)
                cached_path = await cache_video_from_bytes_async(bytes(data), ext=ext)
                mime = SUPPORTED_VIDEO_TYPES.get(ext, "video/mp4")
            else:
                cached_path = await cache_audio_from_bytes_async(bytes(data), ext=ext)
            room.hold(cached_path)
        event.media_urls = [cached_path]
        event.media_types = [mime]
        logger.info("[Telegram] Cached user %s at %s", kind, cached_path)
    except Exception as e:
        logger.warning("[Telegram] Failed to cache %s: %s", kind, _redact_telegram_error_text(e), exc_info=True)
        await adapter._surface_media_cache_failure(msg, event, label, e)


def _first_refusal_in_album(adapter: Any, msg: Any) -> bool:
    """False for the second and later refused items of one album: the user is told once."""
    album = getattr(msg, "media_group_id", None)
    if not album:
        return True
    told = adapter.__dict__.setdefault("_storage_refused_albums", {})
    key = (getattr(getattr(msg, "chat", None), "id", None), str(album))
    if key in told:
        return False
    told[key] = True
    while len(told) > _REFUSED_ALBUMS_KEPT:
        told.pop(next(iter(told)))
    return True


async def surface_storage_refusal(
        adapter: Any, msg: Any, event: Any, kind: str, refused: Any, display_name: Optional[str] = None) -> None:
    """The host had no room for the file: send its text (``gateway.storage_file_refused``) instead of
    the retry notice, and tell the agent the file was not saved and why."""
    named = f" '{display_name}'" if display_name else ""
    with adapter._media_delivery_scope(event.source):
        if _first_refusal_in_album(adapter, msg):
            try:
                adapter._accept_update()
                await msg.reply_text(str(refused))
            except Exception as reply_err:
                logger.warning("[Telegram] Failed to tell the user a %s was refused: %s", kind, reply_err, exc_info=True)
        event.text = adapter._append_observed_note(
            event.text,
            f"[The user sent a {kind}{named} but it was not saved: the bot's file storage is full "
            f"({refused.free_mb} MB free of {refused.limit_mb} MB). They have been told.]")
