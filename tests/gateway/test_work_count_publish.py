"""Druzhok fork: ``active_agents`` in gateway_state.json follows live work, cron included.

A host lifecycle (druzhok) reads ``active_agents`` to decide that a bot may sleep or give up a
queue slot. Before this fix the count was written only at chat-turn boundaries, a write made while
a cron job ran kept the job in the count after it ended, and the heartbeat re-stamped
``updated_at`` without touching it: the bot stayed "busy" for hours.
"""

import threading
import time

import pytest

import cron.scheduler as sched
from gateway import status
from gateway.run import GatewayRunner, _runtime_heartbeat, _write_runtime_status_quiet


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sched.set_running_jobs_changed_hook(None)
    yield tmp_path
    sched.set_running_jobs_changed_hook(None)
    status.flush_runtime_status()


@pytest.fixture()
def runner(monkeypatch):
    """A runner with no chat, managed, API, deferred or delegated work; cron is the real registry."""
    r = object.__new__(GatewayRunner)
    r.adapters = {}
    r._running_agent_count = lambda: 0
    monkeypatch.setattr("gateway.run_shutdown.managed_turn_count", lambda _runner: 0)
    monkeypatch.setattr("agent.subagents.background.active_count", lambda: 0)
    return r


def _state() -> dict:
    assert status.flush_runtime_status(timeout=5.0)
    return status.read_runtime_status() or {}


def _seed(active_agents: int) -> str:
    status.write_runtime_status(gateway_state="running", active_agents=active_agents)
    return _state()["updated_at"]


def _register(job_id: str) -> None:
    assert sched.try_register_running_job(job_id, future=None)


# --- heartbeat ------------------------------------------------------------------------------


def test_heartbeat_with_runner_writes_live_count(home, runner):
    before = _seed(active_agents=1)  # a stale count left by a write made mid-cron-job
    _runtime_heartbeat(runner)()
    rec = _state()
    assert rec["active_agents"] == 0
    assert rec["gateway_state"] == "running"
    assert rec["updated_at"] >= before


def test_heartbeat_without_runner_only_stamps(home):
    before = _seed(active_agents=1)
    beat = _runtime_heartbeat(None)
    assert beat is _write_runtime_status_quiet
    beat()
    rec = _state()
    assert rec["active_agents"] == 1
    assert rec["updated_at"] >= before


# --- fail-awake -------------------------------------------------------------------------------


def _boom(*_a, **_k):
    raise RuntimeError("dictionary changed size during iteration")


@pytest.mark.parametrize("term", ["chat", "managed", "cron", "api"])
def test_unreadable_term_counts_as_busy_never_zero(home, runner, monkeypatch, term):
    _seed(active_agents=0)
    if term == "chat":
        runner._running_agent_count = _boom
    elif term == "managed":
        monkeypatch.setattr("gateway.run_shutdown.managed_turn_count", _boom)
    elif term == "cron":
        monkeypatch.setattr(sched, "get_running_job_ids", _boom)
    else:
        runner._api_server_hook = _boom
    runner._publish_work_count()
    assert _state()["active_agents"] >= 1


def test_cron_read_error_with_job_running_is_busy_unlike_the_drain_count(home, runner, monkeypatch):
    """The drain count swallows a cron read error to 0; the published count must not."""
    _register("job-a")
    real = sched.get_running_job_ids
    try:
        monkeypatch.setattr(sched, "get_running_job_ids", _boom)
        assert runner._active_work_count() == 0  # unchanged drain behaviour
        runner._publish_work_count()
        assert _state()["active_agents"] >= 1
    finally:
        monkeypatch.setattr(sched, "get_running_job_ids", real)
        sched.release_running_job("job-a")


# --- race: count and write are one step under the status lock ---------------------------------


def test_cron_start_write_is_not_overwritten_by_a_paused_heartbeat(home, runner, monkeypatch):
    _seed(active_agents=0)
    paused, computed, at_lock = threading.Event(), threading.Event(), threading.Event()

    def chat_count_then_pause():
        computed.set()
        assert paused.wait(5.0)
        return 0

    # Thread A: a heartbeat publish that pauses after computing its count (cron term read first
    # would see 0 too: nothing is registered yet). In a correct build A holds the status lock now.
    a_runner = object.__new__(GatewayRunner)
    a_runner.adapters = {}
    a_runner._running_agent_count = chat_count_then_pause
    a_runner._running_cron_job_count = lambda: 0
    thread_a = threading.Thread(target=a_runner._publish_work_count)
    thread_a.start()
    assert computed.wait(5.0)

    # Thread B: registers a cron job; its hook publishes. It tries the status lock without
    # blocking first: if A holds it (correct build) it signals and then blocks; if not (a build that
    # counts outside the lock) it writes 1 and finishes before A is released.
    real_lock = status._runtime_status_state_lock

    def hook():
        if real_lock.acquire(blocking=False):
            real_lock.release()
        else:
            at_lock.set()
        runner._publish_work_count()

    sched.set_running_jobs_changed_hook(hook)
    thread_b = threading.Thread(target=_register, args=("job-race",))
    thread_b.start()
    deadline = time.monotonic() + 5.0
    while not at_lock.is_set() and thread_b.is_alive() and time.monotonic() < deadline:
        time.sleep(0.005)
    try:
        paused.set()
        thread_a.join(5.0)
        thread_b.join(5.0)
        assert not thread_a.is_alive() and not thread_b.is_alive()
        assert _state()["active_agents"] == 1
    finally:
        sched.set_running_jobs_changed_hook(None)
        sched.release_running_job("job-race")


# --- cron hook --------------------------------------------------------------------------------


def test_hook_publishes_on_start_and_end(home, runner):
    seen: list[int] = []

    def hook():
        runner._publish_work_count()
        seen.append(_state()["active_agents"])

    _seed(active_agents=0)
    sched.set_running_jobs_changed_hook(hook)
    _register("job-b")
    sched.release_running_job("job-b")
    assert seen == [1, 0]
    assert _state()["active_agents"] == 0


def test_hook_publishes_on_forced_release(home, runner, monkeypatch):
    calls: list[int] = []
    _register("job-stale")
    key = sched._inflight_key("job-stale")
    sched._running_since[key] = time.time() - 24 * 3600  # past any allowance
    monkeypatch.setattr(sched, "_latest_executions_for_releasable_claims", dict)
    monkeypatch.setattr(sched, "_record_stale_release", lambda *a, **k: None)
    sched.set_running_jobs_changed_hook(lambda: calls.append(len(sched.get_running_job_ids())))
    assert sched.sweep_stale_inflight() == ["job-stale"]
    assert calls == [0]


def test_hook_never_runs_under_running_lock(home):
    held: list[bool] = []
    sched.set_running_jobs_changed_hook(lambda: held.append(sched._running_lock.locked()))
    _register("job-c")
    sched.release_running_job("job-c")
    assert held == [False, False]


def test_release_without_registration_does_not_fire(home):
    calls: list[int] = []
    sched.set_running_jobs_changed_hook(lambda: calls.append(1))
    sched.release_running_job("never-registered")
    assert calls == []


def test_hook_failure_never_reaches_the_job(home):
    sched.set_running_jobs_changed_hook(_boom)
    _register("job-d")
    assert "job-d" in sched.get_running_job_ids()
    sched.release_running_job("job-d")
    assert "job-d" not in sched.get_running_job_ids()


def test_no_hook_is_the_cli_path(home):
    sched.set_running_jobs_changed_hook(None)
    _register("job-e")
    sched.release_running_job("job-e")
    assert "job-e" not in sched.get_running_job_ids()


# --- the reported case -----------------------------------------------------------------------


def test_stale_count_from_mid_job_write_clears_at_next_heartbeat(home, runner):
    """A write while a cron job runs records it; the job ends with no hook (old behaviour) and no
    chat turn follows; the heartbeat alone brings the file back to 0."""
    _seed(active_agents=0)
    _register("job-f")
    runner._publish_work_count()  # e.g. a turn-slot release while the job ran
    assert _state()["active_agents"] == 1
    sched.release_running_job("job-f")  # no hook installed
    assert _state()["active_agents"] == 1  # stale until something writes
    _runtime_heartbeat(runner)()
    assert _state()["active_agents"] == 0
