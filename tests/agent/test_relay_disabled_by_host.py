"""Druzhok: HERMES_RELAY_DISABLED keeps every profile on NoopRelayRuntime, never loading nemo_relay."""

import os
import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent(
    """
    import sys
    from agent import relay_runtime as rr
    lease = rr.SESSION_COORDINATOR.acquire_conversation(
        profile_key="/tmp/relay-off-profile", session_id="s1", platform="telegram", model="m",
    )
    assert isinstance(lease.host, rr.NoopRelayRuntime), type(lease.host)
    assert lease.session is None
    assert lease.host.apply_tool_request_intercepts(session_id="s1", tool_name="t", args={"a": 1}) == {"a": 1}
    assert not lease.host.managed_execution_enabled()
    rr.SESSION_COORDINATOR.release_conversation(lease)
    rr.HOST_REGISTRY.shutdown_all()
    print("nemo_relay" in sys.modules)
    """
)


def _run(value):
    env = {k: v for k, v in os.environ.items() if k != "HERMES_RELAY_DISABLED"}
    if value is not None:
        env["HERMES_RELAY_DISABLED"] = value
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def test_disabled_host_never_imports_nemo_relay():
    assert _run("1") == "False"


def test_disabled_flag_spellings():
    from agent import relay_runtime as rr

    for value, expected in [("1", True), ("true", True), ("YES", True), ("0", False), ("", False), ("no", False)]:
        os.environ["HERMES_RELAY_DISABLED"] = value
        try:
            assert rr._relay_disabled_by_host() is expected, value
        finally:
            del os.environ["HERMES_RELAY_DISABLED"]
