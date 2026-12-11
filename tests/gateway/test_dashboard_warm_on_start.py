"""``dashboard.warm_on_start: false`` keeps a supervised gateway from mounting the dashboard at READY.

The mount is ~25 MB of FastAPI heap a host that rarely calls the dashboard (druzhok's bots) never
needs. Off, the first request still mounts it; absent, the gateway warms it as upstream does.
"""
import asyncio
import sys
import types

import pytest

from gateway import run_api, run_bootstrap
from hermes_constants import get_hermes_home


def _write_config(text: str) -> None:
    (get_hermes_home() / "config.yaml").write_text(text, encoding="utf-8")


@pytest.fixture
def warms(monkeypatch):
    calls = []
    monkeypatch.setattr(run_api, "warm_gateway_dashboard", calls.append)
    return calls


def test_warm_skipped_when_config_says_false(warms):
    _write_config("dashboard:\n  warm_on_start: false\n")
    runner = object()
    run_bootstrap._warm_gateway_dashboard_unless_disabled(runner)
    assert warms == []


@pytest.mark.parametrize("config", ["", "dashboard:\n  theme: default\n", "dashboard:\n  warm_on_start: true\n"])
def test_warm_runs_by_default(warms, config):
    _write_config(config)
    runner = object()
    run_bootstrap._warm_gateway_dashboard_unless_disabled(runner)
    assert warms == [runner]


class _Lifespan:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *exc):
        return None


def test_dashboard_mounts_on_first_request_with_warm_off(monkeypatch):
    _write_config("dashboard:\n  warm_on_start: false\n")
    served = []

    async def app(scope, receive, send):
        served.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    app.state = types.SimpleNamespace(gateway_runner=None)
    app.router = types.SimpleNamespace(lifespan_context=lambda _app: _Lifespan())
    web = types.ModuleType("hermes_cli.web_server")
    web.app, web._configure_auth_gate, web._SESSION_TOKEN = app, lambda *a: None, None
    monkeypatch.setitem(sys.modules, "hermes_cli.web_server", web)

    runner = types.SimpleNamespace(session_authority=None)
    mount = run_api.GatewayDashboardMount(runner, types.SimpleNamespace(bound_host="127.0.0.1", bound_port=1))
    runner.session_api = types.SimpleNamespace(app=mount)
    sent = []

    async def gateway():
        run_bootstrap._warm_gateway_dashboard_unless_disabled(runner)  # the READY hook
        await asyncio.sleep(0)
        assert not mount.loaded and not hasattr(runner, "_gateway_dashboard_warmup")

        async def send(message):
            sent.append(message)
        await mount({"type": "http", "method": "GET", "path": "/api/status", "headers": []}, None, send)
        await mount.close()

    asyncio.run(gateway())
    assert served == ["/api/status"]
    assert sent[0]["status"] == 200
