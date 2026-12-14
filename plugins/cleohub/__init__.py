"""cleohub: the hosting service's tools without the MCP SDK.

The host already serves them as a stateless JSON-RPC endpoint (``POST <host>/mcp/cleohub``: ``tools/list``,
``tools/call``, no session). Going through ``mcp_servers`` loaded the whole ``mcp`` package (~17 MB a bot)
for that; this plugin speaks the two calls with httpx instead.

At load the list is fetched once (two tries, short timeouts) and each tool is registered under its own name
in the ``cleohub`` toolset. No host or a failed fetch registers nothing and logs it: the bot runs without
these tools until its next start. A call posts ``tools/call`` and renders the answer the way the MCP
client did: ``isError`` becomes ``{"error": text}``, anything else ``{"result": text}`` plus
``structuredContent`` when the host sent one.

Every call also carries where it was made, so the host can answer only in the chat it came from: ``_origin``
(the calling turn's session platform, chat id, chat type, thread id and user id, ``""`` when unbound) and, for
the tools in ``TURN_TEXT_TOOLS``, ``_turn_text`` (the text of the message that opened the turn, its last
``TURN_TEXT_MAX`` characters, where the user's own words are; ``""`` for a voice note or outside a turn). The host ignores them elsewhere.

The host is ``OPENAI_BASE_URL`` without its ``/v1`` suffix, authenticated with ``OPENAI_API_KEY``: the same
endpoint and tenant key the bot's model calls use.
"""

from __future__ import annotations

import itertools
import json
import logging
import time
from typing import Any, Callable, Optional

import httpx

logger = logging.getLogger(__name__)

PATH = "/mcp/cleohub"
TOOLSET = "cleohub"
LIST_TIMEOUT_S = 5.0
LIST_TRIES = 2
LIST_RETRY_PAUSE_S = 1.0
CALL_TIMEOUT_S = 30.0  # every tool answers in seconds; the host bounds a song's quote at 15 s
TURN_TEXT_TOOLS = frozenset({"cleohub_reminder_add"})
TURN_TEXT_MAX = 8000
_ORIGIN_VARS = (("platform", "HERMES_SESSION_PLATFORM"), ("chat_id", "HERMES_SESSION_CHAT_ID"),
                ("chat_type", "HERMES_SESSION_CHAT_TYPE"), ("thread_id", "HERMES_SESSION_THREAD_ID"),
                ("user_id", "HERMES_SESSION_USER_ID"))
_ids = itertools.count(1)


def _host() -> Optional[tuple[str, dict[str, str]]]:
    """``(endpoint URL, auth headers)``, or None while either is unset."""
    from agent.secret_scope import get_secret
    base = (get_secret("OPENAI_BASE_URL") or "").strip().rstrip("/").removesuffix("/v1")
    key = (get_secret("OPENAI_API_KEY") or "").strip()
    return (base + PATH, {"Authorization": f"Bearer {key}"}) if base and key else None


def _rpc(post: Callable[..., Any], method: str, params: dict, timeout: float) -> dict:
    """One JSON-RPC call; the ``result`` object, or raises with the host's error."""
    host = _host()
    if host is None:
        raise RuntimeError("no host: OPENAI_BASE_URL or OPENAI_API_KEY is unset")
    url, headers = host
    body = {"jsonrpc": "2.0", "id": next(_ids), "method": method, "params": params}
    resp = post(url, json=body, headers=headers, timeout=timeout)
    resp.raise_for_status()
    msg = resp.json()
    if not isinstance(msg, dict):
        raise RuntimeError("not a JSON-RPC answer")
    if "error" in msg:
        err = msg["error"] if isinstance(msg["error"], dict) else {}
        raise RuntimeError(str(err.get("message") or "host error"))
    result = msg.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("answer without a result object")
    return result


def _text(result: dict) -> str:
    parts = [b.get("text", "") for b in result.get("content") or [] if isinstance(b, dict) and b.get("type") == "text"]
    return "\n".join(p for p in parts if p)


def render(result: dict) -> str:
    """A ``tools/call`` result as the MCP client rendered it for the model."""
    from tools.registry import tool_error
    text = _text(result)
    if result.get("isError"):
        return tool_error(text or "tool returned an error")
    payload: dict[str, Any] = {"result": text}
    structured = result.get("structuredContent")
    if isinstance(structured, dict) and structured:
        payload["structuredContent"] = structured
    return json.dumps(payload, ensure_ascii=False)


def call_arguments(name: str, args: Any) -> dict:
    """The model's arguments plus ``_origin`` (and ``_turn_text`` where the host needs it), read from the
    calling turn's own session context only: a call outside a turn sends empty strings."""
    out = dict(args) if isinstance(args, dict) else {}
    out.pop("_origin", None)
    out.pop("_turn_text", None)
    try:
        from gateway.session_context import bound_session_env, bound_turn_event
        out["_origin"] = {key: str(bound_session_env(var) or "") for key, var in _ORIGIN_VARS}
        if name in TURN_TEXT_TOOLS:
            text = getattr(bound_turn_event(), "text", None)
            # The adapter and the turn setup put attached documents and loaded skills IN FRONT of what the
            # user wrote, so the user's own words are the end of the text: keep the last characters.
            out["_turn_text"] = text[-TURN_TEXT_MAX:] if isinstance(text, str) else ""
    except Exception:  # no session machinery here: the host refuses what needs an origin
        logger.debug("cleohub: no session context for %s", name, exc_info=True)
        out["_origin"] = {key: "" for key, _ in _ORIGIN_VARS}
        if name in TURN_TEXT_TOOLS:
            out["_turn_text"] = ""
    return out


def make_handler(name: str, post: Optional[Callable[..., Any]] = None) -> Callable[..., str]:
    def handler(args: Any, **_kw: Any) -> str:
        from tools.registry import tool_error
        try:
            result = _rpc(post or httpx.post, "tools/call", {"name": name, "arguments": call_arguments(name, args)},
                          CALL_TIMEOUT_S)
        except Exception as exc:  # a timeout, a refused call, a broken answer: the model retells it
            logger.warning("cleohub %s failed: %s", name, exc)
            return tool_error(f"{name} is unavailable right now: {exc}")
        return render(result)
    handler.__name__ = f"cleohub_{name}"
    return handler


def fetch_tools(post: Optional[Callable[..., Any]] = None, sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """The host's tool list, ``[]`` when there is no host or it did not answer."""
    post = post or httpx.post
    if _host() is None:
        logger.info("cleohub: no host configured; no tools registered")
        return []
    for attempt in range(1, LIST_TRIES + 1):
        try:
            tools = _rpc(post, "tools/list", {}, LIST_TIMEOUT_S).get("tools")
            return [t for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str)] if isinstance(tools, list) else []
        except Exception as exc:
            logger.warning("cleohub: tools/list failed (try %d/%d): %s", attempt, LIST_TRIES, exc)
            if attempt < LIST_TRIES:
                sleep(LIST_RETRY_PAUSE_S)
    return []


def register(ctx: Any, *, post: Optional[Callable[..., Any]] = None, sleep: Callable[[float], None] = time.sleep) -> None:
    for tool in fetch_tools(post, sleep):
        name = tool["name"]
        description = str(tool.get("description") or "")
        params = tool.get("inputSchema")
        schema = {"name": name, "description": description,
                  "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}}}
        try:
            ctx.register_tool(name=name, toolset=TOOLSET, schema=schema, handler=make_handler(name, post),
                              description=description, emoji="☁️")
        except Exception:
            logger.warning("cleohub: could not register %s", name, exc_info=True)
