"""Fork: a ``sessions-reset.request`` in HERMES_HOME starts every conversation of this home afresh.

An operator tool outside Hermes writes the file (the request time as Unix seconds, ASCII) and restarts
the gateway, or leaves it for the next wake. Boot applies it before anything can route a message
(``run_bootstrap.start_gateway`` calls it right after the session authority exists): every route whose
conversation began before the request time rotates as ``/new`` rotates it, every recoverable gateway row
of that age loses its recoverability, and DM-topic bindings follow. Only conversations that began before
the request time are touched, so a retry never ends one the user began after it. The file goes only
after a read of ``state.db`` itself shows nothing of that age is left to resume; on any failure it stays
and the next start retries. Plugin reset hooks and ``/new``'s end-of-session messages are not fired.

Fork: on a multiplexed gateway each served named profile carries its own request in its own home and applies
it before its adapters connect, at boot and on every hot serve (``apply_profile_sessions_reset_request``). The
contract is this one; only where things live differs (``Location``): the profile's routes are rows of the
launch ``state.db`` under the launch routing scope, keyed in the profile's namespace, while its session rows
and DM-topic bindings are in its own ``state.db``. A request in a multiplexed launch home is not applied.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

REQUEST_FILE = "sessions-reset.request"

# What restart recovery reads as resumable (persistence/sqlite/gateway/_routes.py, the peer queries).
_RECOVERABLE_SQL = (
    "(s.ended_at IS NULL OR s.end_reason IN (SELECT value FROM json_each(:recoverable))"
    " OR s.handoff_state = 'completed')")
# The fence those queries honour: a peer row (the row itself included) ended at a reset boundary after
# this row's activity; the exact-key arm for a keyed row, the routing-tuple arm for a keyless one.
_FENCED_SQL = """EXISTS (SELECT 1 FROM sessions b
    WHERE b.source = s.source AND b.ended_at IS NOT NULL
      AND b.end_reason IN (SELECT value FROM json_each(:resets))
      AND b.ended_at > COALESCE(s.last_activity_at, s.started_at)
      AND CASE WHEN s.session_key IS NOT NULL THEN b.session_key = s.session_key
               ELSE COALESCE(b.user_id, '') = COALESCE(s.user_id, '')
                    AND COALESCE(b.chat_id, '') = COALESCE(s.chat_id, '')
                    AND COALESCE(b.chat_type, '') = COALESCE(s.chat_type, '')
                    AND COALESCE(b.thread_id, '') = COALESCE(s.thread_id, '') END)"""
_ROUTE_SID_SQL = "CASE WHEN json_valid(r.entry_json) THEN json_extract(r.entry_json, '$.session_id') END"
_ROUTE_PLATFORM_SQL = "CASE WHEN json_valid(r.entry_json) THEN json_extract(r.entry_json, '$.platform') END"
# Local chats (CLI, TUI, Desktop, ACP, one-shot runs) and automation rows (cron, kanban, subagents) are not
# messaging conversations: they live by their own receipts and lifecycles, whatever key their row carries.
_NOT_CONVERSATION_SOURCES = ("local", "cron", "kanban", "subagent")
# ``:namespace`` is a route-key prefix: '' takes every route of the scope.
_IN_NAMESPACE_SQL = "substr(r.session_key, 1, length(:namespace)) = :namespace"
_ROUTES_SQL = f"""SELECT r.session_key, {_ROUTE_SID_SQL} AS sid, COALESCE({_ROUTE_PLATFORM_SQL}, '') = 'local'
    FROM gateway_routing r WHERE r.scope = :scope AND {_IN_NAMESPACE_SQL}"""
_UNROUTED_SQL = f"""SELECT s.id FROM sessions s
    WHERE (s.session_key IS NOT NULL OR (s.chat_id IS NOT NULL AND s.chat_type IS NOT NULL))
      AND COALESCE(s.source, '') NOT IN (SELECT value FROM json_each(:not_conversations))
      AND {_RECOVERABLE_SQL} AND NOT {_FENCED_SQL}
      AND s.id NOT IN (SELECT value FROM json_each(:routed))"""
# A compression continuation carries its ancestors' context: a conversation began at its root's start.
# The walk stops where get_compression_lineage stops: a branch, delegate, reset or tool child of this very
# parent is its own start. A continuation copies its parent's config, so a marker naming an older row is
# inherited, not a fork of this parent (``_non_continuation_child_sql``).
_CONFIG_MARK_SQL = "COALESCE(CASE WHEN json_valid(c.model_config) THEN json_extract(c.model_config, '$.{0}') END, '')"
_CONVERSATION_START_SQL = f"""WITH RECURSIVE up(leaf, id) AS (
        SELECT value, value FROM json_each(:ids)
        UNION
        SELECT up.leaf, p.id FROM up JOIN sessions c ON c.id = up.id JOIN sessions p ON p.id = c.parent_session_id
        WHERE p.end_reason = 'compression' AND COALESCE(c.source, '') != 'tool'
          AND {_CONFIG_MARK_SQL.format('_branched_from')} != p.id
          AND {_CONFIG_MARK_SQL.format('_delegate_from')} != p.id
          AND {_CONFIG_MARK_SQL.format('_reset_from')} != p.id)
    SELECT up.leaf, MIN(s.started_at) FROM up JOIN sessions s ON s.id = up.id GROUP BY up.leaf"""
_TOPICS_SQL = """SELECT profile_name, chat_id, thread_id, user_id, session_key, session_id, managed_mode
    FROM telegram_dm_topic_bindings"""
_TOPIC_TABLE = "telegram_dm_topic_bindings"
_TOPIC_MODE_SQL = """SELECT user_id, has_topics_enabled, allows_users_to_create_topics FROM telegram_dm_topic_mode
    WHERE profile_name = ? AND chat_id = ? AND enabled = 1"""


@dataclass(frozen=True)
class ResetRequest:
    path: Path
    requested_at: float
    identity: tuple[int, int, int]  # (st_dev, st_ino, st_mtime_ns): the file this boot read


@dataclass(frozen=True)
class TopicBinding:
    profile_name: str
    chat_id: str
    thread_id: str
    user_id: str
    session_key: str
    session_id: str
    managed_mode: str


@dataclass(frozen=True)
class Leftovers:
    """What ``state.db`` still holds of the conversations that began before the request."""
    routes: tuple[tuple[str, str], ...]  # (session_key, session_id)
    unrouted: tuple[str, ...]
    topics: tuple[TopicBinding, ...]

    @property
    def empty(self) -> bool:
        return not (self.routes or self.unrouted or self.topics)


@dataclass(frozen=True)
class Location:
    """Where one home's conversations live. Standalone all of it is the home's own ``state.db`` and every
    route of its scope; for a served profile the routes are the launch store's, in its namespace."""
    rows: Any  # storage handle on ``rows_db``: session rows and DM-topic bindings
    rows_db: Path
    routing_db: Path
    routing_scope: str
    namespace: str  # route-key prefix of this home's routes; '' = every route of the scope

    def owns(self, session_key: str) -> bool:
        return session_key.startswith(self.namespace)


def read_request(home: Path) -> Optional[ResetRequest]:
    """The pending request in *home*, or None. A link or non-regular file is logged and ignored; empty or
    unreadable content dates the request by the file's mtime."""
    path = home / REQUEST_FILE
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        logger.warning("sessions reset: request file ignored (not a regular file)")
        return None
    identity = (info.st_dev, info.st_ino, info.st_mtime_ns)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as handle:
            opened = os.fstat(handle.fileno())
            raw = handle.read(64) if (opened.st_dev, opened.st_ino) == identity[:2] else b""
        return ResetRequest(path, float(int(raw.decode("ascii").strip())), identity)
    except (OSError, UnicodeDecodeError, ValueError):
        return ResetRequest(path, info.st_mtime, identity)


def _remove_request(request: ResetRequest) -> bool:
    """Unlink the request this boot applied; a file replaced since then (a newer request) stays."""
    try:
        info = os.lstat(request.path)
    except FileNotFoundError:
        return True
    if (info.st_dev, info.st_ino, info.st_mtime_ns) != request.identity:
        return False
    request.path.unlink()
    return True


def _read_only(db_path: Path):
    from hermes_cli.sqlite_safe_read import connect_tracked
    from sqlite_support import read_only_db_uri
    return contextlib.closing(connect_tracked(read_only_db_uri(db_path), uri=True, timeout=30.0,
                                              tracking_path=db_path))


def _tables(conn) -> set:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def read_leftovers(where: Location, requested_at: float) -> Leftovers:
    """Read ``state.db`` itself (never the in-memory index or the sessions.json mirror): the routes,
    recoverable un-routed rows and topic bindings whose conversation began before *requested_at*. Routes
    come from ``where.routing_db``; rows, bindings and every start time from ``where.rows_db``."""
    from persistence.conversation.sessions import RECOVERABLE_END_REASONS
    from persistence.authority.vocabulary import LEGACY_LOCAL_SOURCES
    from persistence.gateway.routing import PEER_RESET_END_REASONS
    if not where.rows_db.exists():
        return Leftovers((), (), ())
    routes, routed, has_routing = [], set(), False
    if where.routing_db.exists():
        with _read_only(where.routing_db) as conn:
            if "gateway_routing" in _tables(conn):
                has_routing = True
                for key, sid, local in conn.execute(
                        _ROUTES_SQL, {"scope": where.routing_scope, "namespace": where.namespace}):
                    if sid:
                        routed.add(sid)
                        if not local:
                            routes.append((key, sid))
    with _read_only(where.rows_db) as conn:
        tables = _tables(conn)
        if "sessions" not in tables:
            return Leftovers((), (), ())
        unrouted = [row[0] for row in conn.execute(_UNROUTED_SQL, {
            "routed": json.dumps(sorted(routed)),
            "not_conversations": json.dumps(sorted({*LEGACY_LOCAL_SOURCES, *_NOT_CONVERSATION_SOURCES})),
            "recoverable": json.dumps(sorted(RECOVERABLE_END_REASONS)),
            "resets": json.dumps(sorted(PEER_RESET_END_REASONS))})] if has_routing else []
        topics = ([TopicBinding(*(str(v or "") for v in row)) for row in conn.execute(_TOPICS_SQL)]
                  if _TOPIC_TABLE in tables else [])
        ids = {sid for _key, sid in routes} | set(unrouted) | {b.session_id for b in topics}
        started = dict(conn.execute(_CONVERSATION_START_SQL, {"ids": json.dumps(sorted(ids))}))

    def before(session_id: str) -> bool:
        began = started.get(session_id)
        return began is not None and float(began) < requested_at

    return Leftovers(tuple((key, sid) for key, sid in routes if before(sid)),
                     tuple(sid for sid in unrouted if before(sid)),
                     tuple(b for b in topics if before(b.session_id)))


async def _rotate_route(runner, session_key: str, old_session_id: str) -> None:
    """The store side of ``/new`` for one route (``_handle_reset_command``), with its route-wake move under
    the same owner lock. Nothing runs yet, so there is no agent, turn or reply to settle. Before the adapters
    connect (boot, or a profile's serve) the old owner is not yet published on the authority (native
    recovery does that after they connect),
    so ``move_route_wakes`` finds no live owner and a wake queued on the old conversation stays there."""
    from agent.subagents.background import interrupt_for_session
    from gateway.session_automation import move_route_wakes, route_owner_lock
    interrupt_for_session(session_key=session_key, reason="session_reset", parent_session_id=old_session_id)
    async with route_owner_lock(runner, old_session_id):
        if await runner.async_session_store.reset_session(session_key) is None:
            # Held until its platform's plugin registers (a profile's own catalog platform, discovered when
            # its adapters start): no entry to rotate, so the route goes and the next pass ends its row.
            await asyncio.to_thread(runner.session_store.drop_held_route, session_key)
            return
        await move_route_wakes(runner, session_key, old_session_id)


def topic_tables_predate_profiles(db_path: Path) -> bool:
    """Whether ``state.db`` still holds a pre-v3 topic binding table (no ``profile_name``), which the
    routing repository migrates on its first topic read (``apply_telegram_topic_migration``)."""
    if not db_path.exists():
        return False
    with _read_only(db_path) as conn:
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info('{_TOPIC_TABLE}')")}
    return bool(columns) and "profile_name" not in columns


def topic_mode(db_path: Path, profile_name: str, chat_id: str) -> Optional[tuple]:
    """The enabled topic-mode row of the chat as ``(user_id, has_topics_enabled,
    allows_users_to_create_topics)``, or None."""
    with _read_only(db_path) as conn:
        return conn.execute(_TOPIC_MODE_SQL, (profile_name, chat_id)).fetchone()


def _end_unrouted(persistence, session_id: str) -> None:
    """End a recoverable un-routed row at a reset boundary. A completed handoff's row stays recoverable
    over an explicit close its source stamped (``cli_close``), which ``promote_to_reset`` keeps: that
    stamp is cleared by the store's compare-and-swap, which refuses compression, boundary ends and rows
    with continuation children, then the row is ended at the boundary. A row it refuses stays as it is;
    the final read decides whether anything is left to recover."""
    from persistence.conversation.sessions import END_REASON_SESSION_RESET
    if persistence.sessions.promote_to_reset(session_id, END_REASON_SESSION_RESET):
        return
    if persistence.sessions.reopen_if_explicitly_closed(session_id, provenance="sessions reset") is not None:
        persistence.sessions.promote_to_reset(session_id, END_REASON_SESSION_RESET)


async def _each(label: str, items, step) -> None:
    """Run ``step`` on every item; one item's failure is logged and the others still run (the final
    state.db read decides whether the reset is done)."""
    for item in items:
        try:
            await step(item)
        except Exception:  # health: allow BLE001 -- one stuck row must not leave the rest unreset
            logger.warning("sessions reset: %s step failed", label, exc_info=True)


def _fix_topic(runner, where: Location, binding: TopicBinding) -> None:
    """Point a topic at its route's fresh session, as ``/new`` inside the topic does. A topic whose key has
    no route of this home left (pruned when idle, bound by ``/topic <id>``, or a key from another
    namespace) loses its binding, so the binding heal cannot switch it back to the ended session; dropping
    a chat's last binding also switches its topic mode off, so the mode is put back as it was. A route still
    on the bound session (its rotation failed) keeps the binding for the next start."""
    persistence, db_path = where.rows, where.rows_db
    entry = (runner.session_store.lookup_by_session_key(binding.session_key)
             if where.owns(binding.session_key) else None)
    if entry is not None:
        if entry.session_id != binding.session_id:
            persistence.routing.bind_topic(
                chat_id=binding.chat_id, thread_id=binding.thread_id, user_id=binding.user_id,
                session_key=binding.session_key, session_id=entry.session_id, managed_mode=binding.managed_mode,
                profile_name=binding.profile_name, expected_session_id=binding.session_id)
        return
    mode = topic_mode(db_path, binding.profile_name, binding.chat_id)
    persistence.routing.delete_topic_binding(
        chat_id=binding.chat_id, thread_id=binding.thread_id, profile_name=binding.profile_name)
    if mode is not None and topic_mode(db_path, binding.profile_name, binding.chat_id) is None:
        user_id, has_topics, allows_creation = mode
        persistence.routing.enable_topic_mode(
            chat_id=binding.chat_id, user_id=user_id, profile_name=binding.profile_name,
            has_topics_enabled=None if has_topics is None else bool(has_topics),
            allows_users_to_create_topics=None if allows_creation is None else bool(allows_creation))


def _home_location(runner) -> Location:
    """A standalone gateway: everything in its own ``state.db``, every route of its scope."""
    from persistence_assembly import store_location
    store = runner.session_store
    persistence = store.persistence
    if persistence is None:
        raise RuntimeError("the session store has no storage handle")
    db_path = store_location(persistence.scope)
    if db_path is None:
        raise RuntimeError("the session store keeps no state.db to verify the reset against")
    return Location(persistence, db_path, db_path, store._routing_scope(), "")


def _profile_location(runner, name: str, home: Path) -> Location:
    """A served profile: routes in the launch store's ``state.db`` under the launch routing scope, keyed
    in the profile's namespace; session rows and DM-topic bindings in the profile's own ``state.db``."""
    from gateway.session import _session_key_namespace
    from persistence_assembly import store_location
    store = runner.session_store
    routing = store._routing_persistence
    own = store._open_persistence_for_active_scope(home=home)
    if routing is None or own is None:
        raise RuntimeError("the routing store or the profile's own store is not open")
    routing_db, rows_db = store_location(routing.scope), store_location(own.scope)
    if routing_db is None or rows_db is None:
        raise RuntimeError("no state.db to verify the reset against")
    return Location(own, rows_db, routing_db, store._routing_scope(), _session_key_namespace(name) + ":")


async def _apply(runner, where: Location, request: ResetRequest) -> tuple[int, int, int, Leftovers]:
    # Nothing began after now; a future-dated request (clock skew) would otherwise count the sessions
    # this reset opens as old ones, and every start would rotate them again.
    cutoff = min(request.requested_at, time.time())
    if await asyncio.to_thread(topic_tables_predate_profiles, where.rows_db):
        await asyncio.to_thread(where.rows.routing.prepare_topic_storage)

    async def leftovers() -> Leftovers:
        return await asyncio.to_thread(read_leftovers, where, cutoff)

    found = await leftovers()
    await _each("route", found.routes, lambda route: _rotate_route(runner, *route))
    found_unrouted = await leftovers()
    await _each("un-routed row", found_unrouted.unrouted,
                lambda sid: asyncio.to_thread(_end_unrouted, where.rows, sid))
    found_topics = await leftovers()
    await _each("topic", found_topics.topics,
                lambda binding: asyncio.to_thread(_fix_topic, runner, where, binding))
    return (len(found.routes), len(found_unrouted.unrouted), len(found_topics.topics), await leftovers())


async def _apply_request(runner, home: Path, label: str, locate, scope=contextlib.nullcontext) -> None:
    """Apply the pending request in *home*, if any, to the conversations *locate* () finds, inside
    *scope* (). Never raises: a failure is logged and the file kept for the next start."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    try:
        request = await asyncio.to_thread(read_request, home)
        if request is None:
            return
        async with scope():
            # A first open of a profile's store runs its schema setup: off the loop (the scope goes along).
            routed, unrouted, topics, left = await _apply(runner, await asyncio.to_thread(locate), request)
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- a failed reset must never block the bot; the next start retries
        logger.warning("sessions reset%s failed; request file kept for the next start", label, exc_info=True)
        return
    if not left.empty:
        logger.warning("sessions reset%s incomplete (state.db still holds routed=%d unrouted=%d topics=%d); "
                       "request file kept for the next start",
                       label, len(left.routes), len(left.unrouted), len(left.topics))
        return
    try:
        removed = await asyncio.to_thread(_remove_request, request)
    except OSError:
        logger.warning("sessions reset%s applied but the request file could not be removed", label, exc_info=True)
        return
    logger.info("sessions reset%s: routed=%d unrouted=%d topics=%d%s", label, routed, unrouted, topics,
                "" if removed else " (a newer request arrived meanwhile; kept)")


async def apply_profile_sessions_reset_request(runner, name: str, home) -> None:
    """Apply the ``sessions-reset.request`` in served profile *name*'s *home* on a multiplexed gateway, before
    anything of it can route a message: at boot before ``runner.start()``; on a hot serve once its home is
    reserved and no earlier authority of it can still write, before its own is built (``serve_profile_runtime``,
    or ``_serve_profile_runtime`` on a runner without authorities). It runs in the profile's runtime scope, as
    its messages do. Never raises."""
    from gateway.run import _async_profile_runtime_scope
    home = Path(home)
    await _apply_request(runner, home, f" for profile '{name}'", lambda: _profile_location(runner, name, home),
                         lambda: _async_profile_runtime_scope(home))


async def apply_sessions_reset_request(runner) -> None:
    """Apply a pending ``sessions-reset.request`` of this gateway's home. Call once at boot, after the
    session authority exists and before the control socket, runtime API or any adapter can route a
    message. Multiplexed, every reserved named profile applies its own instead. Never raises: a failure
    is logged and the file kept for the next start."""
    from hermes_constants import get_hermes_home
    if not getattr(runner.config, "multiplex_profiles", False):
        await _apply_request(runner, Path(get_hermes_home()), "", lambda: _home_location(runner))
        return
    try:
        from gateway.run_runtime import reserved_profile_homes
        homes = reserved_profile_homes(runner)
        pending = await asyncio.to_thread(read_request, homes[0][1]) is not None
    except Exception:  # health: allow BLE001 -- a failed reset must never block the bot; the next start retries
        logger.warning("sessions reset failed; request files kept for the next start", exc_info=True)
        return
    for name, home in homes[1:]:
        await apply_profile_sessions_reset_request(runner, name, home)
    if pending:
        logger.warning("sessions reset: not applied on a multiplexed gateway's launch home; request file kept")
