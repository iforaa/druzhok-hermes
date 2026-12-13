"""The app keeps the same chat ID across compression rotations."""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def chat(monkeypatch, api_store):
    monkeypatch.setenv("DRUZHOK_APP_DELIVERY", "1")
    store = open_persistence(profile_scope())
    api_store(store)
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "test-api-server-key"}))
    adapter._home_stores[str(get_hermes_home())] = store
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if path.startswith("/api/sessions/"):
            app.router.add_route(method, path, handler)
    seed_session(store, "root", "api_server")
    seed_messages(store, "root", {"role": "user", "content": "before"})
    store.sessions.end("root", "compression")
    seed_session(store, "tip", "api_server", parent_session_id="root")
    seed_messages(store, "tip", {"role": "user", "content": "after"})
    try:
        yield app, store
    finally:
        adapter._close_cached_session_dbs()


AUTH = {"Authorization": "Bearer test-api-server-key"}
ROOT = "/api/sessions/root"
BODY = {"role": "assistant", "content": "Пора!"}


@pytest.mark.asyncio
async def test_append_requires_key_and_assistant_message(chat):
    app, store = chat
    async with TestClient(TestServer(app)) as client:
        path = ROOT + "/messages"
        assert (await client.post(path, json=BODY)).status == 401
        for bad in ({"role": "user"}, {"role": "system"}, {"content": " "}, {"content": []}):
            assert (await client.post(path, headers=AUTH, json=BODY | bad)).status == 400
        assert (await client.post("/api/sessions/missing/messages", headers=AUTH, json=BODY)).status == 404
        assert store.coordination.try_acquire_turn_lease(session_id="tip", holder="running")
        assert (await client.post(path, headers=AUTH, json=BODY)).status == 409
        store.coordination.release_turn_lease(session_id="tip", holder="running")
        assert (await client.post(path, headers=AUTH, json=BODY)).status == 200
        response = await client.get(path, headers=AUTH)
        data = (await response.json())["data"]
        assert [(row["role"], row["content"]) for row in data] == [
            ("user", "before"), ("user", "after"), ("assistant", "Пора!")]
        assert store.sessions.get("tip").message_count == 2


@pytest.mark.asyncio
async def test_root_rename_and_delete(chat):
    app, store = chat
    async with TestClient(TestServer(app), headers=AUTH) as client:
        assert (await client.patch(ROOT, json={"title": "Tea"})).status == 200
        assert store.sessions.get_title("root") == "Tea"
        assert store.coordination.try_acquire_compression_lock(session_id="tip", holder="busy", ttl_seconds=60)
        assert (await client.delete(ROOT)).status == 409
        assert store.sessions.get("root") is not None
        store.coordination.release_compression_lock(session_id="tip", holder="busy")
        assert (await client.delete(ROOT)).status == 200
        assert store.sessions.get("root") is None
        assert store.sessions.get("tip") is None
