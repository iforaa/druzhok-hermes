"""App reminders use the compression root and the bot's host credential."""

from datetime import datetime

import httpx
import pytest

from cron import scheduler_delivery as delivery
from cron.job_args import _local_delivery_notice, _origin_from_env
from cron.scheduler_preflight import _preflight_check_delivery
from gateway.session_context import clear_session_vars, set_session_vars
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def test_compressed_api_origin_and_home_fallback(monkeypatch):
    monkeypatch.setenv("DRUZHOK_APP_DELIVERY", "1")
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "123")
    with open_persistence(profile_scope()) as store:
        seed_session(store, "root", "api_server", end_reason="compression")
        seed_session(store, "tip", "api_server", parent_session_id="root")
        tokens = set_session_vars(platform="api_server", chat_id="tip", session_id="tip", async_delivery=False)
        try:
            job = {"id": "j", "deliver": "origin", "origin": _origin_from_env()}
            assert job["origin"] == {"platform": "app", "chat_id": "root"}
            assert _local_delivery_notice(job, None) is None
            assert delivery._resolve_delivery_target(job)["chat_id"] == "root"
            job.pop("origin")
            assert delivery._resolve_delivery_target(job)["platform"] == "telegram"
        finally:
            clear_session_vars(tokens)


@pytest.mark.parametrize("destination,session_id,status", [("origin", "root", 204), ("app", None, 201),
                                                           ("app:side", "side", 302), ("origin", "root", 503)])
def test_app_hook(monkeypatch, destination, session_id, status):
    url = "https://host.invalid/hooks/app-delivery"
    monkeypatch.setenv("DRUZHOK_APP_DELIVERY", "1")
    monkeypatch.setenv("DRUZHOK_APP_DELIVERY_URL", url)
    monkeypatch.setenv("OPENAI_API_KEY", "tenant-key")
    calls = []

    def post(endpoint, **kwargs):
        calls.append((endpoint, kwargs))
        return httpx.Response(status)

    monkeypatch.setattr(httpx, "post", post)
    job = {"id": "j", "name": "Tea", "deliver": destination}
    if destination == "origin":
        job["origin"] = {"platform": "app", "chat_id": "root"}
    assert _preflight_check_delivery(job) is None
    error = delivery._deliver_result(job, "Пора!")
    (endpoint, request), = calls
    assert endpoint == url
    assert request["headers"]["Authorization"] == "Bearer tenant-key"
    body = request["json"]
    assert datetime.fromisoformat(body.pop("at")).tzinfo
    assert body == {"job_id": "j", "job_name": "Tea", "text": "Пора!", "session_id": session_id}
    assert (error is None) == (status < 300)
    assert bool(job.get("last_delivery_reached_none")) == (status >= 300)
