"""``hermes storage gc`` on a stopped home: frees old staging, settled retained inputs and idle scratch,
keeps everything else (a live admission's input included), and refuses while the gateway runs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.storage_gc import storage_command

PNG = b"\x89PNG\r\n\x1a\n"


def _home() -> Path:
    return Path(os.environ["HERMES_HOME"])


def _file(path: Path, size: int, hours_old: float, data: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data + b"\x00" * (size - len(data)))
    _age(path, hours_old)
    return path


def _age(path: Path, hours_old: float) -> None:
    then = time.time() - hours_old * 3600
    os.utime(path, (then, then))


def _gc(capsys) -> tuple[int, dict]:
    code = storage_command(SimpleNamespace(storage_action="gc"))
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.endswith("\n")  # the host parses exactly one JSON line
    return code, json.loads(out)


def _admitted_inputs(home: Path) -> tuple[Path, Path]:
    """Two retained native inputs a day and more old: one a live admission still holds, one settled."""
    from gateway.platforms.base import get_image_cache_dir
    from gateway.session_ingress_media import capture_native_media
    from persistence.sqlite.authority._admission_store import admit_session_input, cancel_session_input
    from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_session
    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        seed_session(store, "s", "test")
        db = raw_holder(store)
        epoch = begin_runtime_epoch(db, instance_id="current")
        retained = {}
        for name, size in (("live.png", 600), ("settled.png", 900)):
            media = capture_native_media([_file(get_image_cache_dir() / name, size, 0, PNG)])
            payload = {"text": name, "attachments_v1": {"media": media, "media_types": ["image/png"]}}
            row, _ = admit_session_input(db, epoch=epoch, principal_id="p", session_id="s", request_id=name,
                                         payload=payload)
            retained[name] = (Path(media[0]["path"]), row["admission_id"])
        cancel_session_input(db, epoch=epoch, admission_id=retained["settled.png"][1])
    finally:
        store.close()
    for path, _ in retained.values():
        _age(path, 25)
    return retained["live.png"][0], retained["settled.png"][0]


def test_gc_frees_its_three_places_and_nothing_else(capsys, monkeypatch):
    from gateway import session_ingress_media
    monkeypatch.setattr(session_ingress_media, "_last_sweep", {})
    home = _home()
    kept = [_file(home / rel, 100, 48) for rel in (
        "workspace/case/contract.pdf", "memories/MEMORY.md", "mnemosyne/graph.db", "sessions/s.json",
        "skills/notes/SKILL.md", "logs/agent.log", "cache/images/img_old.jpg")]
    documents, scratch = home / "cache" / "documents", home / "cache" / "scratch"
    old_staging = _file(documents / "doc_old_case.zip", 1000, 2)
    kept.append(_file(documents / "doc_new_case.zip", 1000, 0.2))  # under an hour: may still be on its way in
    live, settled = _admitted_inputs(home)
    kept.append(live)
    idle = _file(scratch / "zipwork" / "part.bin", 3000, 2)
    _age(idle.parent, 2)
    kept.append(_file(scratch / "recent" / "part.bin", 3000, 0.5))
    _age(kept[-1].parent, 0.5)

    code, result = _gc(capsys)

    assert (code, result) == (0, {"ok": True, "freed_bytes": 1000 + 900 + 3000,
                                  "by_place": {"staging": 1000, "retained": 900, "scratch": 3000}})
    assert not old_staging.exists() and not settled.exists() and not idle.parent.exists()
    assert [path for path in kept if not path.exists()] == []
    assert (home / "state.db").exists()


@pytest.mark.platforms("linux", "macos")
def test_gc_refuses_while_the_gateway_holds_its_lock(capsys):
    home = _home()
    old_staging = _file(home / "cache" / "documents" / "doc_old.zip", 1000, 2)
    holder = subprocess.Popen(
        [sys.executable, "-c", "import fcntl, sys, time; f = open(sys.argv[1], 'a+'); "
         "fcntl.flock(f, fcntl.LOCK_EX); print('held', flush=True); time.sleep(60)", str(home / "gateway.lock")],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        code, result = _gc(capsys)
    finally:
        holder.kill()
        holder.wait()

    assert (code, result) == (3, {"ok": False, "error": "gateway_running"})
    assert old_staging.exists()


def test_gc_refuses_while_a_multiplexing_gateway_serves_the_profile(capsys, monkeypatch):
    from gateway import status
    home = _home()
    old_staging = _file(home / "cache" / "documents" / "doc_old.zip", 1000, 2)
    served = []
    monkeypatch.setattr(status, "multiplexer_liveness_for_profile",
                        lambda profile_dir: served.append(Path(profile_dir)) or (4242, {"gateway_state": "running"}))

    assert _gc(capsys) == (3, {"ok": False, "error": "gateway_running"})
    assert served == [home] and old_staging.exists()


def test_a_gateway_cannot_take_the_home_while_gc_is_deleting(capsys, monkeypatch):
    from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership
    from hermes_cli import storage_gc
    home = _home()
    _file(home / "cache" / "documents" / "doc_old.zip", 1000, 2)
    boots = []

    def prune_while_a_gateway_boots(scratch):
        boot = ProfileOwnership()
        try:
            boot.reserve([home])  # what gateway boot and a multiplexer's hot-serve take
            boots.append("started")
        except OwnershipConflict:
            boots.append("excluded")
        finally:
            boot.close()
    monkeypatch.setattr(storage_gc, "_prune_scratch", prune_while_a_gateway_boots)

    code, result = _gc(capsys)

    assert boots == ["excluded"]
    assert (code, result["by_place"]["staging"]) == (0, 1000)


def test_a_permission_error_while_sweeping_is_a_failure_not_a_running_gateway(capsys, monkeypatch):
    """Exit 3 tells the host to retry later; a sweep that cannot read a folder must say what failed."""
    from hermes_cli import storage_gc

    def unreadable(scratch):
        raise PermissionError(13, "Permission denied", str(scratch))
    monkeypatch.setattr(storage_gc, "_prune_scratch", unreadable)

    assert _gc(capsys) == (1, {"ok": False, "error": "PermissionError"})
