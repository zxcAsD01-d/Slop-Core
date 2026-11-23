import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import logging
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING

from database.jsonutil import ArchiveError, Object, dumps, identifier, loads, obj
from database.store import Store

if TYPE_CHECKING:
    from database.bot_state import BotState

    from .autonomous import AmbientDebouncer
    from .config import Config
    from .engagement import Engagement

LOG = logging.getLogger(__name__)


def event_scope(event: Object) -> tuple[str, str, str] | None:
    if event.get("post_type") == "meta_event":
        return None
    account = identifier(event.get("self_id"), "事件 self_id")
    if event.get("message_type") == "group" or event.get("notice_type") == "group_recall":
        return account, "group", identifier(event.get("group_id"), "事件群号")
    if event.get("message_type") == "private" or event.get("notice_type") == "friend_recall":
        sender = identifier(event.get("user_id"), "事件发送者")
        target = event.get("target_id") if sender == account else sender
        if target is None:
            # 不猜测缺少接收者的自发私聊，以免归入机器人自身会话。
            raise ArchiveError("自发私聊缺少 target_id，无法确定目标会话")
        return account, "private", identifier(target, "事件目标 QQ")
    return None


def ingest(store: Store, event: Object, bot_state: "BotState | None" = None, *,
           archive_account: str = "", engagement: "Engagement | None" = None,
           autonomous: bool = False, debouncer: "AmbientDebouncer | None" = None) -> str:
    from database.policy import can_receive_chat

    scope = event_scope(event)
    if scope is None:
        return "ignored"
    account, kind, peer = scope
    if archive_account and account != archive_account:
        return "ignored"
    is_target = store.is_target(*scope)
    if not is_target and (not archive_account or event.get("post_type") not in {"message", "message_sent", "notice"}):
        return "ignored"
    if not can_receive_chat(store, account, kind, peer):
        sender = event.get("sender")
        name = event.get("group_name") if kind == "group" else (
            sender.get("nickname") if isinstance(sender, dict) and str(event.get("user_id")) == peer else "")
        if name:
            with store.db:
                store.conversation(account, kind, peer, str(name))
        return "ignored"
    if not is_target:
        sender = event.get("sender")
        name = event.get("group_name") if kind == "group" else (
            sender.get("nickname") if isinstance(sender, dict) and str(event.get("user_id")) == peer else "")
        store.target(account, kind, peer, str(name or ""))
    raw = dumps(event)
    key = hashlib.sha256(raw.encode()).hexdigest()
    with store.db:
        inserted = store.db.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?)",
                                    (key, account, kind, peer, str(event.get("post_type", "")),
                                     raw, int(time.time()))).rowcount
        if not inserted:
            result = "duplicate"
        elif event.get("post_type") in {"message", "message_sent"}:
            store.message(account, kind, peer, event, "event")
            result = "stored"
        elif event.get("notice_type") in {"group_recall", "friend_recall"}:
            store.db.execute("""UPDATE messages SET recalled=1,updated_at=?
                WHERE account_id=? AND kind=? AND peer_id=? AND message_id=?""",
                             (int(time.time()), account, kind, peer,
                              identifier(event.get("message_id"), "撤回消息 ID")))
            result = "stored"
        else:
            result = "stored"
    if bot_state is not None:
        from .cognition import observe_message
        from .runtime import enqueue_event

        if event.get('post_type') in {'message', 'message_sent'}:
            observe_message(store, bot_state, account, kind, peer,
                            identifier(event.get('message_id'), '观察消息 ID'))
        elif event.get('notice_type') in {'group_recall', 'friend_recall'}:
            bot_state.cognition.revoke(account, kind, peer,
                                       identifier(event.get('message_id'), '撤回消息 ID'))
            if kind == 'group':
                bot_state.invalidate_phrases(account, peer)
        enqueue_event(bot_state, event, kind, peer, archive=store, engagement=engagement,
                      autonomous=autonomous, debouncer=debouncer)
    return result


def event_authorized(token: str, authorization: str, signature: str, body: bytes) -> bool:
    if not token:
        return False
    if hmac.compare_digest(authorization.encode(), ("Bearer " + token).encode()):
        return True
    if not signature:
        return False
    digest = hmac.new(token.encode(), body, "sha1").hexdigest()
    return hmac.compare_digest(signature.encode(), ("sha1=" + digest).encode())


def event_handler(store: Store, token: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/events":
                self.reply(404, {"error": "请上报至 /events"})
                return
            auth = self.headers.get("Authorization", "")
            signature = self.headers.get("X-Signature", "")
            if not signature and not event_authorized(token, auth, "", b""):
                self.reply(401, {"error": "unauthorized"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8 * 1024 * 1024:
                    self.reply(413, {"error": "请求体大小无效"})
                    return
                self.connection.settimeout(10)
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ArchiveError("事件请求体不完整")
                if not event_authorized(token, auth, signature, body):
                    self.reply(401, {"error": "unauthorized"})
                    return
                result = ingest(store, obj(loads(body.decode("utf-8")), "事件"))
                self.reply(200, {"result": result})
            except (ArchiveError, ValueError, UnicodeError) as error:
                LOG.warning("事件校验失败：%s", error)
                self.reply(400, {"error": "事件格式无效，未确认入库"})
            except Exception:
                LOG.exception("事件处理失败")
                self.reply(500, {"error": "事件入库失败"})

        def reply(self, status: int, payload: Object) -> None:
            body = dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serve(store: Store, host: str, port: int, token: str) -> None:
    if not token:
        raise ArchiveError("请先设置 ARCHIVE_EVENT_TOKEN，再配置 NapCat HTTP Client 的 token")
    server = HTTPServer((host, port), event_handler(store, token))
    LOG.info("上报监听 http://%s:%s/events，仅接收 targets 表允许的会话", host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


async def serve_bot(store: Store, state: "BotState", host: str, port: int, token: str,
                    config: "Config", model_url: str, model_id: str, model_key: str,
                    send_enabled: bool) -> None:
    """Async event receiver and bot worker share their SQLite connections safely."""
    if not token:
        raise ArchiveError("请先设置 ARCHIVE_EVENT_TOKEN，再配置 NapCat HTTP Client 的 token")
    from aiohttp import web

    from database.policy import (
        cognition_groups,
        configured_live_groups,
        configured_proactive_groups,
        is_strict_receive,
    )
    from database.settings import BotSettings
    from database.topic_library import TopicLibrary

    from .autonomous import AmbientDebouncer, AutonomousProactiveInitiator
    from .diagnostics import (
        DIAGNOSTIC_HEADER,
        check,
        database_check,
        decision_checks,
        model_checks,
        napcat_check,
        result,
    )
    from .engagement import Engagement
    from .llm import ModelConfig
    from .management import MANAGEMENT_HEADER, BotManagement
    from .model_runtime import ModelRuntime
    from .phrases import GroupPhraseBook
    from .runtime import run_worker
    from .selector import KevSelector
    from .sync import llbot_message

    rows = store.db.execute("SELECT account_id FROM accounts LIMIT 2").fetchall()
    if len(rows) != 1:
        raise ArchiveError("实时归档要求数据库中只有一个已绑定的 QQ 账号")
    account = str(rows[0][0])
    wakeup = asyncio.Event()
    diagnostics_lock = asyncio.Lock()
    last_report = 0
    model_config = (ModelConfig(model_url, model_id, model_key, checkpoint=config.bot_model_checkpoint)
                    if model_url and model_id else None)
    decision_config = (ModelConfig(config.bot_decision_url, config.bot_decision_id,
                                   config.bot_decision_key, timeout=5, checkpoint=config.bot_decision_checkpoint)
                       if config.bot_decision_url else None)
    model = ModelRuntime(model_config)
    phrase_book = GroupPhraseBook(store, state)
    autonomous = config.bot_reply_engine == 'autonomous'
    debouncer = AmbientDebouncer() if autonomous else None
    engagement = (Engagement(store, state, config.bot_live_since)
                  if send_enabled and config.bot_followups_enabled and model.model
                  else None)

    async def receive(request: web.Request) -> web.Response:
        nonlocal last_report
        auth = request.headers.get("Authorization", "")
        signature = request.headers.get("X-Signature", "")
        if not signature and not event_authorized(token, auth, "", b""):
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            raw = await request.read()
            if not 0 < len(raw) <= 8 * 1024 * 1024:
                return web.json_response({"error": "请求体大小无效"}, status=413)
            if not event_authorized(token, auth, signature, raw):
                return web.json_response({"error": "unauthorized"}, status=401)
            event = obj(loads(raw.decode("utf-8")), "事件")
            if config.bridge == 'llbot':
                event = llbot_message(event)
            result_status = ingest(store, event, state, archive_account=account, engagement=engagement,
                                   autonomous=autonomous, debouncer=debouncer)
            last_report = int(time.time())
            if result_status != "ignored" and event.get("post_type") == "message":
                wakeup.set()
            return web.json_response({"result": result_status})
        except web.HTTPRequestEntityTooLarge:
            raise
        except (ArchiveError, ValueError, UnicodeError) as error:
            LOG.warning("机器人事件校验失败：%s", error)
            return web.json_response({"error": "事件格式无效，未确认入库"}, status=400)
        except Exception:
            LOG.exception("机器人事件处理失败")
            return web.json_response({"error": "事件入库失败"}, status=500)

    def require_loopback(request: web.Request) -> None:
        remote = request.remote or ""
        try:
            if not ipaddress.ip_address(remote).is_loopback:
                raise web.HTTPNotFound()
        except ValueError as error:
            raise web.HTTPNotFound() from error

    def live_groups() -> list[str]:
        return configured_live_groups(store, account, send_enabled, config.bot_live_since)

    def proactive_groups() -> list[str]:
        return configured_proactive_groups(store, account, send_enabled, config.bot_live_since)

    def configuration() -> Object:
        groups = live_groups()
        p_groups = proactive_groups()
        lex_stats = state.lexicon.stats(account)
        return {'napcat_url': config.url, 'transport': config.transport,
                'event_auth': bool(token), 'model_url': model_url, 'model_id': model_id,
                'model_timeout': model_config.timeout if model_config else None,
                'model_auth': bool(model_key), 'live_groups': groups,
                'proactive_groups': p_groups,
                'humanize_delay': config.bot_humanize_delay,
                'lexicon_count': lex_stats['enabled'],
                'strict_receive': is_strict_receive(store, account),
                'prompt_version': config.bot_prompt_version, 'model_checkpoint': config.bot_model_checkpoint,
                'reply_engine': config.bot_reply_engine, 'autonomous_mode': autonomous,
                'decision_url': config.bot_decision_url, 'decision_id': config.bot_decision_id,
                'decision_checkpoint': config.bot_decision_checkpoint,
                'decision_cache_entries': state.db.execute('SELECT COUNT(*) FROM bot_decision_cache').fetchone()[0],
                'followups_enabled': engagement is not None and bool(groups)}

    def group_phrase_summaries() -> list[Object]:
        groups: list[Object] = []
        for group in sorted(cognition_groups(store, account)):
            if not store.is_target(account, 'group', group):
                continue
            phrases = phrase_book.examples(account, group)
            groups.append({'group_id': group, 'count': len(phrases)})
        return groups

    preview_selector = KevSelector(decision_config, prompt_version=config.bot_prompt_version) if decision_config else None
    preview_initiator = AutonomousProactiveInitiator(model.model, selector=preview_selector) if model.model else None

    async def preview_proactive(group_id: str) -> Object:
        if preview_initiator is None:
            return {'ok': False, 'group_id': group_id, 'reason': 'no_model'}
        return await preview_initiator.propose(store, state, account, group_id, force=True)

    management = BotManagement(store, TopicLibrary(state.cognition, store), BotSettings(state.cognition),
                               account, configuration, state=state, proactive_preview=preview_proactive)

    async def manage(request: web.Request) -> web.Response:
        require_loopback(request)
        if request.headers.get(MANAGEMENT_HEADER) != '1' or 'Origin' in request.headers:
            raise web.HTTPForbidden()
        return await management.handle(request)

    async def diagnostics(request: web.Request) -> web.Response:
        require_loopback(request)
        if request.headers.get(DIAGNOSTIC_HEADER) != '1':
            raise web.HTTPForbidden()
        if diagnostics_lock.locked():
            return web.json_response({'error': '已有配置检查正在运行'}, status=409)
        async with diagnostics_lock:
            databases = [database_check('聊天归档', store.db, 'messages'),
                         database_check('机器人状态库', state.db, 'bot_jobs')]
            napcat, models, decisions = await asyncio.gather(
                check('NapCat / QQ', lambda: napcat_check(config, account)), model_checks(model_config),
                decision_checks(decision_config))
            report_state = ('ok' if last_report and time.time() - last_report < 300 else 'warn')
            report_detail = ('5 分钟内收到通过鉴权的上报' if report_state == 'ok'
                             else '鉴权已启用；近 5 分钟无上报，空闲群也可能出现此状态')
            checks = [result('事件接收', report_state, report_detail),
                      result('机器人队列', 'fail' if worker.done() else 'ok',
                             '处理器已停止' if worker.done() else '串行处理器运行中'), napcat, *databases, *models,
                      *decisions]
            return web.json_response({'checked_at': int(time.time()), 'config': configuration(), 'checks': checks,
                                      'phrase_books': group_phrase_summaries()})

    async def health(request: web.Request) -> web.Response:
        require_loopback(request)
        running = not worker.done()
        worker_error = ""
        if worker.done() and not worker.cancelled():
            failure = worker.exception()
            if failure is not None:
                worker_error = type(failure).__name__
        try:
            queue = state.metrics()
            cognition = state.cognition.metrics()
        except sqlite3.Error:
            LOG.exception("机器人队列健康查询失败")
            return web.json_response({"error": "机器人队列不可读"}, status=503)
        groups = live_groups()
        return web.json_response({"running": True, "worker_running": running,
                                 "worker_error": worker_error, "queue": queue,
                                 "cognition": {**cognition, "mode": "serial",
                                               "enabled": bool(model_url and model_id)},
                                 "checked_at": int(time.time()), "last_event_at": last_report,
                                 "send_enabled": send_enabled,
                                 "humanize_delay": config.bot_humanize_delay,
                                 "followups_enabled": engagement is not None and bool(groups),
                                 "live_groups": groups,
                                 "proactive_groups": proactive_groups(),
                                 "model_configured": bool(model_url and model_id),
                                 "model_id": model_id if model_url and model_id else "",
                                 "prompt_version": config.bot_prompt_version,
                                 "reply_engine": config.bot_reply_engine,
                                 "autonomous_mode": autonomous,
                                 "model_checkpoint": config.bot_model_checkpoint,
                                 "decision_checkpoint": config.bot_decision_checkpoint,
                                 "model": model.status()})

    app = web.Application(client_max_size=8 * 1024 * 1024)
    event_path = '/events/llbot' if config.bridge == 'llbot' else '/events'
    app.router.add_post(event_path, receive)
    app.router.add_get("/health", health)
    app.router.add_post("/diagnostics", diagnostics)
    app.router.add_get("/management/{resource}", manage)
    app.router.add_post("/management/{resource}", manage)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    worker = asyncio.create_task(
        run_worker(store, state, config, model, send_enabled, wakeup, engagement, debouncer=debouncer)
    )
    probe = asyncio.create_task(model.maintain())
    try:
        await site.start()
        LOG.info("机器人事件监听 http://%s:%s%s", host, port, event_path)
        await worker
    finally:
        worker.cancel()
        probe.cancel()
        try:
            with contextlib.suppress(asyncio.CancelledError):
                await probe
            with contextlib.suppress(asyncio.CancelledError):
                await worker
        finally:
            await runner.cleanup()
