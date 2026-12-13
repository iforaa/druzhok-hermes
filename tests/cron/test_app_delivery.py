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
        parent = "root"
        for i in range(100):
            parent = seed_session(store, f"segment-{i}", "api_server", parent_session_id=parent,
                                  end_reason="compression")
        seed_session(store, "tip", "api_server", parent_session_id=parent)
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
                                                           ("app", "root", 200),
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
    if session_id == "root":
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


@pytest.mark.parametrize("status", [202, 500])
def test_queued_app_reminder_redacts_name_and_records_outcome(monkeypatch, status):
    from cron import executions, jobs, scheduler

    monkeypatch.setenv("DRUZHOK_APP_DELIVERY", "1")
    monkeypatch.setenv("DRUZHOK_APP_DELIVERY_URL", "https://host.invalid/hooks/app-delivery")
    monkeypatch.setenv("OPENAI_API_KEY", "tenant-key")
    secret = "sk-" + "A" * 32
    calls = []

    def post(endpoint, **kwargs):
        calls.append(kwargs["json"])
        return httpx.Response(status)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(scheduler, "run_job", lambda job, **kw: (True, "raw", f"Tea {secret}", None))
    job = jobs.create_job(prompt="p", name=f"Reminder {secret}", schedule="every 1h",
                          origin={"platform": "app", "chat_id": "root"})
    scheduler.run_one_job(job)
    assert scheduler.drain_delivery_queue({}, None) == 1
    payload, = calls
    assert secret not in payload["job_name"] and secret not in payload["text"]
    assert payload["session_id"] == "root"
    assert executions.latest_execution(job["id"])["delivery_outcome"] == ("delivered" if status == 202 else "failed")


def test_disabled_app_origin_never_falls_back_to_home(monkeypatch):
    monkeypatch.delenv("DRUZHOK_APP_DELIVERY", raising=False)
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "123")
    job = {"id": "j", "deliver": "origin", "origin": {"platform": "app", "chat_id": "root"}}
    assert _preflight_check_delivery(job) == "app delivery is disabled"
    assert delivery._resolve_delivery_target(job)["platform"] == "app"


def test_child_job_inherits_main_chat(monkeypatch):
    from cron.job_args import _resolve_cron_context_deliver
    from cron.scheduler import _reload_dotenv_and_publish_delivery_target
    from gateway.session_context import _VAR_MAP

    monkeypatch.setenv("DRUZHOK_APP_DELIVERY", "1")
    tokens = set_session_vars(platform="cron", cron_session="1")
    try:
        _reload_dotenv_and_publish_delivery_target({"id": "parent", "deliver": "app"})
        assert _resolve_cron_context_deliver("origin") == "app"
    finally:
        for part in ("PLATFORM", "CHAT_ID", "THREAD_ID"):
            _VAR_MAP[f"HERMES_CRON_AUTO_DELIVER_{part}"].set("")
        clear_session_vars(tokens)
