"""The bundled ``cleohub`` plugin: the host's tools over plain JSON-RPC, no MCP SDK.

Loaded through real discovery from a temp ``HERMES_HOME``; HTTP goes to a stub, never the network.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import hermes_yaml as yaml
import httpx
import pytest

from hermes_cli import plugins as plugins_mod

TOOLS = [
    {"name": "cleohub_storage", "description": "Место для файлов",
     "inputSchema": {"type": "object", "properties": {}, "required": []}},
    {"name": "cleohub_set_avatar", "description": "Аватар",
     "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}},
]


class _Resp:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad", request=httpx.Request("POST", "http://x"), response=httpx.Response(self.status_code))

    def json(self):
        return self._body


class _Host:
    """Answers tools/list from TOOLS and tools/call from ``calls``; records every request."""

    def __init__(self, call_result=None, fail_list=0):
        self.requests: list[tuple[str, dict, dict, float]] = []
        self.call_result = call_result or {"content": [{"type": "text", "text": "ok"}], "isError": False}
        self.fail_list = fail_list

    def __call__(self, url, json=None, headers=None, timeout=None):
        self.requests.append((url, json, headers, timeout))
        if json["method"] == "tools/list":
            if self.fail_list:
                self.fail_list -= 1
                raise httpx.ConnectError("down")
            return _Resp({"jsonrpc": "2.0", "id": json["id"], "result": {"tools": TOOLS}})
        return _Resp({"jsonrpc": "2.0", "id": json["id"], "result": self.call_result})


class _Ctx:
    def __init__(self):
        self.tools: dict[str, dict] = {}

    def register_tool(self, **kw):
        self.tools[kw["name"]] = kw


@pytest.fixture
def host_env(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://10.77.0.1:4000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "tenant-key")


@pytest.fixture
def plugin(monkeypatch, host_env):
    host = _Host()
    monkeypatch.setattr(httpx, "post", host)
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["cleohub"]}}))
    manager = plugins_mod.get_plugin_manager()
    manager.discover_and_load(force=True)
    loaded = manager._plugins["cleohub"]
    assert loaded.error is None
    yield loaded.module, host
    manager.unload()


def test_discovery_registers_every_host_tool_in_the_cleohub_toolset(plugin):
    from tools.registry import registry
    module, host = plugin
    url, body, headers, timeout = host.requests[0]
    assert url == "http://10.77.0.1:4000/mcp/cleohub"
    assert body["method"] == "tools/list" and headers == {"Authorization": "Bearer tenant-key"}
    for tool in TOOLS:
        assert registry.get_toolset_for_tool(tool["name"]) == "cleohub"


def test_register_builds_schemas_from_input_schema(host_env):
    from plugins import cleohub
    ctx = _Ctx()
    cleohub.register(ctx, post=_Host(), sleep=lambda s: None)
    avatar = ctx.tools["cleohub_set_avatar"]
    assert avatar["toolset"] == "cleohub"
    assert avatar["schema"] == {"name": "cleohub_set_avatar", "description": "Аватар", "parameters": TOOLS[1]["inputSchema"]}


def test_a_call_is_one_tools_call_and_renders_like_the_mcp_client(host_env):
    from plugins import cleohub
    host = _Host({"content": [{"type": "text", "text": "Свободно 900 МБ"}], "structuredContent": {"free_mb": 900}, "isError": False})
    out = json.loads(cleohub.make_handler("cleohub_storage", host)({}))
    assert out == {"result": "Свободно 900 МБ", "structuredContent": {"free_mb": 900}}
    url, body, _headers, timeout = host.requests[-1]
    empty = {"platform": "", "chat_id": "", "chat_type": "", "thread_id": "", "user_id": ""}
    assert body["method"] == "tools/call" and body["params"] == {"name": "cleohub_storage", "arguments": {"_origin": empty}}
    assert timeout == cleohub.CALL_TIMEOUT_S


class _Event:
    def __init__(self, text):
        self.text = text


def _bound(**kw):
    from gateway.session_context import clear_session_vars, set_session_vars
    import contextlib

    @contextlib.contextmanager
    def cm():
        tokens = set_session_vars(**kw)
        try:
            yield
        finally:
            clear_session_vars(tokens)
    return cm()


def test_every_call_carries_the_turns_origin_and_drops_a_forged_one(host_env):
    from plugins import cleohub
    host = _Host()
    with _bound(platform="telegram", chat_id="42", chat_type="dm", thread_id="7", user_id="42",
                turn_event=_Event("напомни в 9 позвонить маме")):
        cleohub.make_handler("cleohub_storage", host)({"_origin": {"chat_id": "1"}, "_turn_text": "x", "a": 1})
    args = host.requests[-1][1]["params"]["arguments"]
    assert args == {"a": 1, "_origin": {"platform": "telegram", "chat_id": "42", "chat_type": "dm", "thread_id": "7",
                                        "user_id": "42"}}


def test_only_the_reminder_add_call_carries_the_turn_text_cut_at_the_limit(host_env):
    from plugins import cleohub
    host = _Host()
    long = "д" * 50 + "я" * cleohub.TURN_TEXT_MAX  # an attached document comes first, the user's words last
    with _bound(platform="telegram", chat_id="42", chat_type="dm", user_id="42", turn_event=_Event(long)):
        cleohub.make_handler("cleohub_reminder_add", host)({"text": "Позвонить маме", "_turn_text": "forged"})
    args = host.requests[-1][1]["params"]["arguments"]
    assert args["_turn_text"] == "я" * cleohub.TURN_TEXT_MAX
    assert args["_origin"]["chat_id"] == "42" and args["text"] == "Позвонить маме"
    host2 = _Host()
    with _bound(platform="telegram", chat_id="42", chat_type="dm", user_id="42", turn_event=_Event(long)):
        cleohub.make_handler("cleohub_storage", host2)({})
    assert "_turn_text" not in host2.requests[-1][1]["params"]["arguments"]


def test_reminder_add_outside_a_turn_sends_empty_origin_and_text(host_env):
    from plugins import cleohub
    host = _Host()
    with _bound(platform="", chat_id=""):
        cleohub.make_handler("cleohub_reminder_add", host)({"text": "x"})
    args = host.requests[-1][1]["params"]["arguments"]
    assert args["_turn_text"] == "" and set(args["_origin"].values()) == {""}


def test_a_tool_error_and_a_failed_call_reach_the_model_as_errors(host_env):
    from plugins import cleohub
    err = cleohub.make_handler("cleohub_invite", _Host({"content": [{"type": "text", "text": "Нет кода"}], "isError": True}))({})
    assert json.loads(err) == {"error": "Нет кода"}

    def down(*a, **k):
        raise httpx.ReadTimeout("slow")
    failed = json.loads(cleohub.make_handler("cleohub_invite", down)({}))
    assert "cleohub_invite is unavailable" in failed["error"]


def test_list_is_retried_once_then_nothing_is_registered(host_env):
    from plugins import cleohub
    ctx = _Ctx()
    cleohub.register(ctx, post=_Host(fail_list=1), sleep=lambda s: None)
    assert set(ctx.tools) == {"cleohub_storage", "cleohub_set_avatar"}
    ctx = _Ctx()
    cleohub.register(ctx, post=_Host(fail_list=2), sleep=lambda s: None)
    assert ctx.tools == {}


def test_no_host_no_request(monkeypatch):
    from plugins import cleohub
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    host = _Host()
    ctx = _Ctx()
    cleohub.register(ctx, post=host, sleep=lambda s: None)
    assert ctx.tools == {} and host.requests == []


def test_the_plugin_never_imports_the_mcp_sdk():
    code = "import sys; import plugins.cleohub; print('mcp' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=Path(__file__).parents[2])
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "False"
