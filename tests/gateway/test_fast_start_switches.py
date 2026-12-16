"""Fork start-time switches for hosts that wake bots often (druzhok).

``plugins.catalog_recovery: false`` skips the start-time catalog plugin recovery and its parse of the
in-tree catalog; ``gateway.boot_settle_seconds`` sets the pause after the adapters connect (upstream's
fixed 1 s). Absent, both behave as upstream.
"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import run_platform_reconcile, run_startup
from hermes_cli.plugin_catalog import catalog_recovery_enabled
from hermes_constants import get_hermes_home


def _write_config(text: str) -> None:
    (get_hermes_home() / "config.yaml").write_text(text, encoding="utf-8")


# ── plugins.catalog_recovery ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("config", ["", "plugins:\n  enabled: [cleohub]\n", "plugins:\n  catalog_recovery: true\n",
                                    "plugins:\n  catalog_recovery: \"false\"\n"])
def test_catalog_recovery_on_unless_literally_false(config):
    _write_config(config)
    assert catalog_recovery_enabled() is True


def test_catalog_recovery_off_when_false():
    _write_config("plugins:\n  catalog_recovery: false\n")
    assert catalog_recovery_enabled() is False


def _stub_recoveries(monkeypatch):
    calls = []
    import hermes_cli.catalog_platforms as catalog_platforms
    import hermes_cli.left_core_migration.migrate as migrate
    monkeypatch.setattr(migrate, "_attempt", lambda home, **k: calls.append(("left-core", Path(home))) or [])
    monkeypatch.setattr(catalog_platforms, "recover_in",
                        lambda home, **k: calls.append(("catalog", Path(home))) or [])
    migrate._attempted.clear()
    migrate._attempted_with.clear()
    return calls


def test_gateway_start_recovers_nothing_when_off(monkeypatch):
    _write_config("plugins:\n  catalog_recovery: false\n")
    calls = _stub_recoveries(monkeypatch)
    assert asyncio.run(run_platform_reconcile.recover_plugins_for_start()) == (False, None)
    assert calls == []


def test_gateway_start_recovers_by_default(monkeypatch):
    _write_config("")
    calls = _stub_recoveries(monkeypatch)
    assert asyncio.run(run_platform_reconcile.recover_plugins_for_start()) == (False, None)
    assert [kind for kind, _ in calls] == ["left-core", "catalog"]


def test_each_home_reads_its_own_switch(monkeypatch, tmp_path):
    """Multiplexing: a launch profile that turned it off does not turn it off for another home."""
    calls = _stub_recoveries(monkeypatch)
    other = tmp_path / "other-home"
    other.mkdir()
    (other / "config.yaml").write_text("", encoding="utf-8")
    _write_config("plugins:\n  catalog_recovery: false\n")
    assert run_startup.recover_left_core_in(get_hermes_home(), hydrate_secrets=False) == []
    assert calls == []
    assert run_startup.recover_left_core_in(other, hydrate_secrets=False) == []
    assert calls == [("left-core", other), ("catalog", other)]


def test_agent_build_retry_is_off_too_but_a_terminal_still_recovers(monkeypatch):
    from hermes_cli.left_core_migration import recover_at_startup
    _write_config("plugins:\n  catalog_recovery: false\n")
    calls = _stub_recoveries(monkeypatch)
    assert recover_at_startup() == []
    assert calls == []
    assert recover_at_startup(say=lambda _m: None) == []
    assert [kind for kind, _ in calls] == ["left-core"]


# ── gateway.boot_settle_seconds ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("config, expected", [
    ("", 1.0),
    ("gateway:\n  boot_settle_seconds: 0\n", 0.0),
    ("gateway:\n  boot_settle_seconds: 0.25\n", 0.25),
    ("gateway:\n  boot_settle_seconds: -3\n", 0.0),
    ("gateway:\n  boot_settle_seconds: 99\n", 10.0),
    ("gateway:\n  boot_settle_seconds: soon\n", 1.0),
    ("gateway:\n  boot_settle_seconds: true\n", 1.0),
    ("gateway:\n  boot_settle_seconds: .nan\n", 1.0),
    ("gateway:\n  boot_settle_seconds: null\n", 1.0),
])
def test_boot_settle_seconds(config, expected):
    _write_config(config)
    assert run_startup.boot_settle_seconds() == expected


class _Stop(Exception):
    pass


def _wiring_sleeps(monkeypatch, connected_count):
    """The sleeps _start_finish_wiring takes before its boot sends (stopped there)."""
    import gateway.run as gateway_run
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    async def noop(*_a, **_k):
        return None

    async def stop(*_a, **_k):
        raise _Stop

    monkeypatch.setattr(run_startup.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(gateway_run, "_restart_notification_pending", lambda: False)
    monkeypatch.setattr(gateway_run, "_planned_restart_notification_pending", lambda: False)
    runner = SimpleNamespace(_start_post_connect_services=noop, _await_startup_boot_sends=stop)
    with pytest.raises(_Stop):
        asyncio.run(gateway_run.GatewayRunner._start_finish_wiring(runner, connected_count))
    return sleeps


def test_settle_pause_default_is_one_second(monkeypatch):
    _write_config("")
    assert _wiring_sleeps(monkeypatch, 1) == [1.0]


def test_settle_pause_skipped_at_zero(monkeypatch):
    _write_config("gateway:\n  boot_settle_seconds: 0\n")
    assert _wiring_sleeps(monkeypatch, 1) == []


def test_no_settle_pause_without_connected_adapters(monkeypatch):
    _write_config("")
    assert _wiring_sleeps(monkeypatch, 0) == []
