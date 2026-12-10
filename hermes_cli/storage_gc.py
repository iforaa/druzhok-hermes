"""``hermes storage gc``: free this home's temporary copies while its gateway is stopped.

Run by the bot's host after the bot went to sleep. Three places, nothing else:

- ``staging``: top-level files in ``cache/documents/`` older than an hour (the copy an adapter
  downloads before native admission retains its own);
- ``retained``: ``sweep_settled_media``, which deletes settled native inputs past their 24 h, as the
  gateway does itself (``cache/documents/native-inputs/``);
- ``scratch``: ``cache/scratch/`` entries idle for an hour, through the scratch prune.

Never ``workspace/``, ``state.db*``, ``mnemosyne/``, ``memories/``, ``sessions/``, ``skills/`` or
``logs/`` (the scratch prune writes its own audit line there). Native inputs are protected by
in-process leases a separate process cannot see, so this refuses to run while this home's gateway
holds ``gateway.lock``, or while a multiplexing gateway serves this profile (a served profile holds
no lock of its own). Imports no agent: it has to finish in seconds on a cold disk.

Prints one JSON line: ``{"ok": true, "freed_bytes": N, "by_place": {"staging", "retained",
"scratch"}}``; exit 0. A running gateway: ``{"ok": false, "error": "gateway_running"}``, exit 3.
Any other failure: ``{"ok": false, "error": "<code>"}``, exit 1.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

STAGING_MAX_AGE_S = 3600
SCRATCH_MAX_IDLE_HOURS = 1.0
EXIT_GATEWAY_RUNNING = 3


class _Refused(Exception):
    def __init__(self, code: str, exit_code: int) -> None:
        super().__init__(code)
        self.code, self.exit_code = code, exit_code


def _regular_size(path: Path) -> int:
    """Bytes deleting *path* frees: a regular file's size, 0 for anything else or a hard-linked file."""
    st = path.lstat()
    return st.st_size if stat.S_ISREG(st.st_mode) and st.st_nlink == 1 else 0


def _tree_size(root: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(root, onerror=lambda _e: None):
        for name in files:
            try:
                total += _regular_size(Path(dirpath) / name)
            except OSError:
                continue
    return total


def _freed(root: Path, collect: Callable[[], Any]) -> int:
    """What *collect* removed under *root*, measured as the bytes there before minus after."""
    before = _tree_size(root)
    collect()
    return max(0, before - _tree_size(root))


def remove_old_staging(documents: Path, now: float) -> int:
    """Delete top-level regular files in *documents* not modified for ``STAGING_MAX_AGE_S``."""
    freed = 0
    try:
        entries = list(os.scandir(documents))
    except FileNotFoundError:
        return 0
    for entry in entries:
        try:
            st = entry.stat(follow_symlinks=False)
            if not stat.S_ISREG(st.st_mode) or now - st.st_mtime < STAGING_MAX_AGE_S:
                continue
            os.unlink(entry.path)
        except OSError as exc:
            logger.warning("storage gc: kept %s: %s", entry.path, exc)
            continue
        freed += st.st_size if st.st_nlink == 1 else 0
    return freed


def _sweep_retained(home: Path) -> None:
    db_path = home / "state.db"
    if not db_path.exists():
        return
    from gateway.session_ingress_media import sweep_settled_media
    from persistence_assembly import open_persistence, profile_scope
    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        sweep_settled_media(store)
    finally:
        store.close()


def _prune_scratch(scratch: Path) -> None:
    from hermes_constants import prune_scratch_dir
    prune_scratch_dir(scratch, max_idle_hours=SCRATCH_MAX_IDLE_HOURS)


def _gateway_serves(home: Path) -> bool:
    """A live gateway serves *home*: its own (``gateway.lock``; unreadable counts as running) or a
    multiplexer serving it as one of its profiles."""
    from gateway.status import is_gateway_runtime_lock_active, multiplexer_liveness_for_profile
    return is_gateway_runtime_lock_active(home / "gateway.lock") or multiplexer_liveness_for_profile(home) is not None


def collect(home: Path, *, now: float | None = None) -> dict[str, Any]:
    """Free the three places of *home*; raises ``_Refused`` while a gateway serves it."""
    from hermes_constants import get_hermes_dir
    if _gateway_serves(home):
        raise _Refused("gateway_running", EXIT_GATEWAY_RUNNING)
    documents = get_hermes_dir("cache/documents", "document_cache", home=home)
    by_place = {
        "staging": remove_old_staging(documents, time.time() if now is None else now),
        "retained": _freed(documents / "native-inputs", lambda: _sweep_retained(home)),
        "scratch": _freed(home / "cache" / "scratch", lambda: _prune_scratch(home / "cache" / "scratch")),
    }
    return {"ok": True, "freed_bytes": sum(by_place.values()), "by_place": by_place}


def storage_command(args: Any) -> int:
    """``hermes storage <action>``: only ``gc``."""
    from hermes_constants import get_hermes_home
    if getattr(args, "storage_action", None) != "gc":
        print("usage: hermes storage gc", file=sys.stderr)
        return 2
    try:
        result, code = collect(get_hermes_home()), 0
    except _Refused as refused:
        result, code = {"ok": False, "error": refused.code}, refused.exit_code
    except Exception as exc:  # health: allow BLE001 -- CLI boundary: the caller only reads the JSON line
        logger.exception("storage gc failed")
        result, code = {"ok": False, "error": type(exc).__name__}, 1
    print(json.dumps(result), flush=True)
    return code
