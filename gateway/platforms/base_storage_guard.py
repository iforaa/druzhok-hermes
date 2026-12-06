"""Incoming-file guard: ask the bot's host for room before downloading an inbound file.

Before an adapter downloads a file whose size it knows, :func:`reserve_inbound_media` fires
``pre_media_download``. A plugin may refuse (``{"action": "refuse", "free_mb", "limit_mb"}``: the
file is not downloaded and :class:`MediaRefused` carries the user-facing text) or hold room for it
(``{"ref": "<id>"}``). The room covers the downloaded copy and the copy native admission retains,
so it is given back (``post_media_download`` with the refs) when the download fails, or when
:func:`release_captured_media` sees the downloaded path captured. A path never captured (an event
that never reaches native admission) is given back by the next reservation once ``HOLD_MAX_S`` old;
the host expires what is never given back. With no plugin on the hook nothing is asked.

Under multiplexing an adapter downloads before ``handle_message`` binds the routed profile, so the
caller passes that profile's scope: the reserve asks the routed bot's plugins, and the release goes
back to the same profile's plugins wherever it fires (capture, or another profile's next download).
"""
from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from typing import Any

HOLD_MAX_S = 120.0
_held: dict[str, tuple[MediaReservation, float]] = {}  # downloaded path -> (its room, held since)
_held_lock = threading.Lock()


class MediaRefused(ValueError):
    """The host has no room for an inbound file; ``str()`` is the text for the user, rendered when
    shown so it follows the language and locale overlay of the profile in scope then."""

    def __init__(self, free_mb: int, limit_mb: int) -> None:
        super().__init__(free_mb, limit_mb)
        self.free_mb, self.limit_mb = free_mb, limit_mb

    def __str__(self) -> str:
        from agent.i18n import t
        return t("gateway.storage_file_refused", free_mb=self.free_mb, limit_mb=self.limit_mb)


class MediaReservation:
    """Room held for one inbound file, used as ``async with``: room not handed to capture with
    :meth:`hold` by the end of the block (a failed download or cache write) is given back there."""

    def __init__(self, platform: str, refs: list[str], home: Path) -> None:
        self._platform, self._refs, self._home, self._held = platform, refs, home, False

    async def __aenter__(self) -> MediaReservation:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if not self._held:
            self.release()

    def hold(self, path: str) -> None:
        """Keep the room until native admission captures *path* (or, once ``HOLD_MAX_S`` old, until the
        next reservation sweeps it; the host expires what is never given back)."""
        self._held = True
        if self._refs:
            with _held_lock:
                _held[str(path)] = (self, time.monotonic())

    def release(self) -> None:
        refs, self._refs = self._refs, []
        if refs:
            from hermes_cli.lifecycle import invoke_hook
            from hermes_constants import reset_hermes_home_override, set_hermes_home_override
            token = set_hermes_home_override(self._home)  # the plugins that granted the refs
            try:
                invoke_hook("post_media_download", platform=self._platform, refs=refs)
            finally:
                reset_hermes_home_override(token)


def _whole_mb(value: Any) -> int:
    return max(0, int(value)) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


async def reserve_inbound_media(size: Any, *, platform: str, scope: Any = None) -> MediaReservation:
    """Room for *size* bytes about to be downloaded; raises :class:`MediaRefused`. An unknown size
    (``None``, ``0``) asks nothing: the guard covers files whose size is known before download.
    *scope* (a context manager) binds the profile the file is for while its plugins are asked."""
    _release_stale_holds()
    from hermes_cli.lifecycle import ainvoke_hook, hook_known_unused
    from hermes_constants import get_hermes_home
    with scope if scope is not None else contextlib.nullcontext():
        home = get_hermes_home()
        known = isinstance(size, int) and not isinstance(size, bool) and size > 0
        if not known or hook_known_unused("pre_media_download"):
            return MediaReservation(platform, [], home)
        results = [r for r in await ainvoke_hook("pre_media_download", platform=platform, size=size)
                   if isinstance(r, dict)]
    room = MediaReservation(platform, [r["ref"] for r in results if isinstance(r.get("ref"), str) and r["ref"]], home)
    refused = next((r for r in results if r.get("action") == "refuse"), None)
    if refused is not None:
        room.release()  # whatever another plugin granted: nothing is downloaded
        raise MediaRefused(_whole_mb(refused.get("free_mb")), _whole_mb(refused.get("limit_mb")))
    return room


def release_captured_media(paths: Any) -> None:
    """Give back the room held for *paths*: their capture into native admission finished or failed."""
    with _held_lock:
        found = [_held.pop(str(path))[0] for path in paths if str(path) in _held]
    for reservation in found:
        reservation.release()


def _release_stale_holds() -> None:
    cutoff = time.monotonic() - HOLD_MAX_S
    with _held_lock:
        found = [_held.pop(path)[0] for path, (_, since) in list(_held.items()) if since < cutoff]
    for reservation in found:
        reservation.release()


async def read_and_cache_guarded(response: Any, *, media_type: str, cache_fn: Any, ext: str, inbound: bool) -> str:
    """Body of a URL download (``_read_httpx_body_with_limit``) cached through *cache_fn*. For an
    *inbound* file, room is reserved for the response's ``Content-Length`` first; no header, or an
    encoded body whose header is not the size written to disk: nothing is asked. Over the media cap:
    too large, not refused. Room is asked of the ambient profile (adapters on this path download
    before the routed profile is bound; Telegram, which does not use it, passes its routed scope)."""
    import asyncio
    from gateway.platforms.base import (
        _read_httpx_body_with_limit, get_inbound_media_max_bytes, validate_inbound_media_size)
    declared = (response.headers.get("content-length") or "").strip()
    encoded = (response.headers.get("content-encoding") or "identity").strip().lower() != "identity"
    size = int(declared) if inbound and declared.isdigit() and not encoded else None
    if size is not None:
        validate_inbound_media_size(size, media_type=media_type, max_bytes=get_inbound_media_max_bytes())
    async with await reserve_inbound_media(size, platform="url") as room:
        content = await _read_httpx_body_with_limit(response, media_type=media_type)
        path = await asyncio.to_thread(cache_fn, content, ext)
        room.hold(path)
    return path
