"""WAL on gVisor sandbox mounts: ``HERMES_ALLOW_WAL_ON_SANDBOX_FS=1`` lifts the cross-VM (9p) refusal.

Inside a gVisor sandbox every mount reads as ``9p`` but all access goes through one sentry, so WAL is safe. Without
the opt-in, the cross-VM refusal must stay exactly as it was.
"""

import sqlite3

import pytest

import hermes_state_wal
from hermes_state_wal import _detect_cross_vm_fs, apply_wal_with_fallback

ENV = "HERMES_ALLOW_WAL_ON_SANDBOX_FS"
ROOT_9P = "1 0 0:20 / / rw,relatime - 9p none rw,trans=fd"


@pytest.mark.platforms("linux")
class TestSandboxOptIn:
    @pytest.fixture(autouse=True)
    def _isolate(self, monkeypatch):
        monkeypatch.setattr(hermes_state_wal, "is_sqlite_wal_reset_vulnerable", lambda *a, **k: False)
        monkeypatch.setattr(hermes_state_wal, "resolve_journal_mode", lambda: "wal")
        monkeypatch.setattr(hermes_state_wal, "_cross_vm_fs_cache", {})
        monkeypatch.setattr(hermes_state_wal, "_cross_vm_warned_paths", set())
        monkeypatch.delenv(ENV, raising=False)

    @pytest.mark.parametrize("value,flagged", [(None, True), ("0", True), ("", True), ("1", False)])
    def test_only_exact_opt_in_unflags_a_9p_mount(self, tmp_path, monkeypatch, value, flagged):
        mi = tmp_path / "mountinfo"
        mi.write_text(ROOT_9P + "\n")
        if value is not None:
            monkeypatch.setenv(ENV, value)
        assert _detect_cross_vm_fs("/opt/data/state.db", mountinfo_path=str(mi)) is flagged

    def test_fresh_db_on_sandbox_9p_gets_wal_only_with_opt_in(self, tmp_path, monkeypatch):
        monkeypatch.setattr(hermes_state_wal, "_mountinfo_fstype", lambda *a, **k: "9p")
        with sqlite3.connect(str(tmp_path / "refused.db")) as conn:
            assert apply_wal_with_fallback(conn, db_label="refused.db") == "delete"

        monkeypatch.setattr(hermes_state_wal, "_cross_vm_fs_cache", {})
        monkeypatch.setenv(ENV, "1")
        with sqlite3.connect(str(tmp_path / "sandbox.db")) as conn:
            assert apply_wal_with_fallback(conn, db_label="sandbox.db") == "wal"
            assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
