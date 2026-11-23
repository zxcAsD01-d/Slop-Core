"""机器人运行核心与数据库命令行入口。"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sqlite3
import sys
from pathlib import Path

from database import foundation
from database.bot_state import BotState
from database.jsonutil import ArchiveError, Json, Object, identifier, obj, objects
from database.policy import (
    grant_learning_group,
    set_ambient_allowed_group,
    set_proactive_allowed_group,
    set_receive_chat,
    set_reply_allowed_group,
)
from database.presets import PRESET_QUICK_KEYS
from database.store import Store

from .client import Client
from .config import Config
from .events import serve, serve_bot
from .sync import Syncer, SyncOptions


def output(value: Json) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def add_target(parser_obj: argparse.ArgumentParser) -> None:
    target = parser_obj.add_mutually_exclusive_group(required=True)
    target.add_argument("--group", help="目标群号")
    target.add_argument("--friend", help="目标好友 QQ")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Slop-Core 机器人运行核心与 SQLite 归档命令行")
    root.add_argument("--env", type=Path, default=Path(".env"), help="环境变量配置文件路径")
    root.add_argument("--db", type=Path, help="覆盖 ARCHIVE_DB")
    commands = root.add_subparsers(dest="command", required=True)

    for name in ("init", "doctor", "contacts", "stats"):
        commands.add_parser(name)

    sync = commands.add_parser("sync", help="回填指定群聊或好友历史消息")
    add_target(sync)
    sync.add_argument("--page-size", type=int, default=100)
    sync.add_argument("--pages", type=int, default=20)
    sync.add_argument("--delay", type=float, default=0.3)
    mode = sync.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="从缓存游标续拉")
    mode.add_argument("--incremental", action="store_true", help="从最新页回溯，遇整页已存消息后停止")

    query_cmd = commands.add_parser("query", help="检索本地已归档聊天记录")
    add_target(query_cmd)
    query_cmd.add_argument("--account", help="多账号数据库需指定")
    query_cmd.add_argument("--limit", type=int, default=50)
    query_cmd.add_argument("--text", help="中文可用的子串搜索")
    query_cmd.add_argument("--fts", help="FTS5 表达式；中文优先使用 --text")
    query_cmd.add_argument("--output", type=Path, help="将结果导出为 JSONL")

    events_cmd = commands.add_parser("serve", help="启动事件接收服务（加 --bot 同步启动机器人核心）")
    events_cmd.add_argument("--host", default="127.0.0.1")
    events_cmd.add_argument("--port", type=int, default=8766)
    events_cmd.add_argument("--bot", action="store_true", help="同时运行机器人事件队列与认知管线")

    foundation_cmd = commands.add_parser("bot-foundation", help="初始化并查询群与人物基础库")
    foundation_cmd.add_argument("--account")
    lookup = foundation_cmd.add_mutually_exclusive_group()
    lookup.add_argument("--group", help="查看指定群的活跃人物")
    lookup.add_argument("--person", help="查看人物及其跨群来源")

    grant = commands.add_parser("bot-group-grant", help="授权本地模型只读学习已归档的群")
    grant.add_argument("--group", required=True)
    grant.add_argument("--account")

    policy_cmd = commands.add_parser("bot-group-policy", help="配置群接收、回复、自主插话与主动话题权限")
    policy_cmd.add_argument("--group", required=True, help="目标群号")
    policy_cmd.add_argument("--account")
    policy_cmd.add_argument("--receive", choices=("on", "off"), help="是否允许接收并归档消息")
    policy_cmd.add_argument("--reply", choices=("on", "off"), help="是否允许在该群真实回复")
    policy_cmd.add_argument("--ambient", choices=("on", "off"), help="是否允许自主无 @ 语境插话")
    policy_cmd.add_argument("--proactive", choices=("on", "off"), help="是否允许冷场主动发起话题")

    commands.add_parser("bot-model-check", help="检查本机模型服务及已配置模型 ID")

    learn = commands.add_parser("bot-learn", help="只读分析已归档的指定学习群消息")
    learn.add_argument("--group", required=True, help="已授权的学习群号")
    learn.add_argument("--account")
    learn.add_argument("--limit", type=int, default=500)

    reply_add = commands.add_parser("bot-reply-add", help="添加本群已审核快捷回复")
    reply_add.add_argument("--group", required=True)
    reply_add.add_argument("--account")
    reply_add.add_argument("--trigger", required=True)
    reply_add.add_argument("--kind", required=True, choices=("direct", "quote", "face", "sticker", "reaction"))
    reply_add.add_argument("--payload", required=True, help="回复载荷 JSON 对象")

    reply_list = commands.add_parser("bot-reply-list", help="列出本群已启用的快捷回复注册项")
    reply_list.add_argument("--group", required=True)
    reply_list.add_argument("--account")

    global_reply_add = commands.add_parser("bot-global-reply-add", help="添加带场景说明的全局快速候选")
    global_reply_add.add_argument("--trigger", required=True)
    global_reply_add.add_argument("--kind", required=True, choices=("direct", "quote", "face", "sticker", "reaction"))
    global_reply_add.add_argument("--payload", required=True, help="回复载荷 JSON 对象")
    global_reply_add.add_argument("--scenario", required=True, help="适用与不适用场景说明（12–600 字）")

    commands.add_parser("bot-global-reply-list", help="列出已启用的全局快速候选（含默认预设）")
    commands.add_parser("bot-presets-seed", help="幂等写入内置预设快速候选（hyw、nb、666）")

    phrases = commands.add_parser("bot-phrases", help="列出指定学习群的高频短句候选")
    phrases.add_argument("--group", required=True)
    phrases.add_argument("--limit", type=int, default=50)

    phrase_review = commands.add_parser("bot-phrase-review", help="审核学习群高频短句候选")
    phrase_review.add_argument("--group", required=True)
    phrase_review.add_argument("--phrase", required=True)
    phrase_review.add_argument("--status", required=True, choices=("approved", "rejected"))

    lex_add = commands.add_parser("bot-lexicon-add", help="添加或更新分群/全局黑话词条")
    lex_add.add_argument("--account")
    lex_add.add_argument("--group", default="", help="群号；留空表示全局作用域")
    lex_add.add_argument("--term", required=True)
    lex_add.add_argument("--meaning", required=True)
    lex_add.add_argument("--referent", default="")
    lex_add.add_argument("--hint", default="")
    lex_add.add_argument("--alias", action="append", default=[])

    lex_list = commands.add_parser("bot-lexicon-list", help="查询分群/全局黑话词条")
    lex_list.add_argument("--account")
    lex_list.add_argument("--group", default=None)
    lex_list.add_argument("--search", default="")

    return root


def identity(client: Client, store: Store) -> str:
    if client.config.transport == "webui":
        login_status = obj(client.webui("/QQLogin/CheckLoginStatus", {}))
        if login_status.get("isLogin") is not True:
            raise ArchiveError(f"QQ 尚未就绪（{login_status.get('loginPhase', 'offline')}），请在登录后重试")
    login = obj(client.call("get_login_info"))
    version = obj(client.call("get_version_info"))
    status = obj(client.call("get_status"))
    if status.get("online") is not True:
        raise ArchiveError("QQ 当前不在线，停止采集")
    return store.account(login, version)


def contacts(client: Client, store: Store, account: str) -> Object:
    result: Object = {"friends": [], "groups": []}
    definitions = [
        ("private", "get_friend_list", "user_id", "nickname", "friends"),
        ("group", "get_group_list", "group_id", "group_name", "groups"),
    ]
    with store.db:
        for kind, action, id_key, name_key, collection in definitions:
            entries: list[Json] = []
            for row in objects(client.call(action)):
                peer = identifier(row.get(id_key), id_key)
                name = str(row.get("remark") or row.get(name_key, ""))
                store.conversation(account, kind, peer, name)
                entries.append({"id": peer, "name": name})
            result[collection] = entries
    return result


def local_account(store: Store, account: str | None) -> str:
    if account:
        return account
    rows = store.db.execute("SELECT account_id FROM accounts").fetchall()
    if len(rows) != 1:
        raise ArchiveError("请用 --account 指定数据库中的 QQ 账号")
    return str(rows[0][0])


def query(args: argparse.Namespace, store: Store) -> None:
    if not 1 <= args.limit <= 100000:
        raise ArchiveError("limit 需在 1–100000 内")
    rows = store.query(
        local_account(store, args.account),
        "group" if args.group else "private",
        args.group or args.friend,
        args.limit,
        args.text,
        args.fts,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        output({"rows": len(rows), "output": str(args.output.resolve())})
    else:
        output(rows)


def checked_reply_group(store: Store, account: str, value: str) -> str:
    group = identifier(value, "目标群号")
    if not store.is_target(account, "group", group):
        raise ArchiveError("请先将该群纳入当前账号归档")
    return group


def dispatch(args: argparse.Namespace, config: Config, store: Store) -> None:
    if args.command == "init":
        state = BotState(config.bot_database, seed_presets=True)
        try:
            output({
                "schema_version": 1,
                "archive_database": str((args.db or config.database).resolve()),
                "bot_database": str(config.bot_database.resolve()),
                "preset_quick_candidates": list(PRESET_QUICK_KEYS),
            })
        finally:
            state.close()
    elif args.command == "stats":
        output(store.stats())
    elif args.command == "bot-foundation":
        account = local_account(store, args.account)
        foundation.initialize(store)
        if args.group:
            output(foundation.group_people(store, account, args.group))
        elif args.person:
            output(foundation.person(store, account, args.person))
        else:
            output(foundation.summary(store, account))
    elif args.command == "bot-group-grant":
        account = local_account(store, args.account)
        group = identifier(args.group, "目标群号")
        grant_learning_group(store, account, group)
        output({"group": group, "model_read": True, "send_allowed": False})
    elif args.command == "bot-group-policy":
        account = local_account(store, args.account)
        group = identifier(args.group, "目标群号")
        changed: Object = {"account_id": account, "group_id": group}
        if args.receive is not None:
            set_receive_chat(store, account, "group", group, args.receive == "on")
            changed["receive_enabled"] = args.receive == "on"
        if args.reply is not None:
            set_reply_allowed_group(store, account, group, args.reply == "on")
            changed["reply_enabled"] = args.reply == "on"
        if args.ambient is not None:
            set_ambient_allowed_group(store, account, group, args.ambient == "on")
            changed["ambient_enabled"] = args.ambient == "on"
        if args.proactive is not None:
            set_proactive_allowed_group(store, account, group, args.proactive == "on")
            changed["proactive_enabled"] = args.proactive == "on"
        output(changed)
    elif args.command == "query":
        query(args, store)
    elif args.command == "serve":
        if args.bot:
            state = BotState(config.bot_database, recover_jobs=True, seed_presets=True)
            try:
                asyncio.run(
                    serve_bot(
                        store,
                        state,
                        args.host,
                        args.port,
                        config.event_token,
                        config,
                        config.bot_model_url,
                        config.bot_model_id,
                        config.bot_model_key,
                        config.bot_send_enabled,
                    )
                )
            finally:
                state.close()
        else:
            serve(store, args.host, args.port, config.event_token)
    elif args.command == "bot-learn":
        if not 1 <= args.limit <= 2000:
            raise ArchiveError("学习窗口须在 1–2000 条内")
        from .pipeline import (
            BotPipeline,
            RegistryDecisionModel,
            StatisticalDialogueLearner,
        )
        from .runtime import build_learner

        account = local_account(store, args.account)
        group = identifier(args.group, "学习群号")
        state = BotState(config.bot_database)
        try:
            learner = (
                build_learner(config.bot_model_url, config.bot_model_id, config.bot_model_key)
                if config.bot_model_url
                else StatisticalDialogueLearner()
            )
            pipeline = BotPipeline(store, state, RegistryDecisionModel(), None, None, frozenset({group}))
            result = pipeline.learn(account, group, learner, args.limit)
            output({
                "source_group": group,
                "read_only": True,
                "analysis": type(learner).__name__,
                "useful_candidates": len(result.useful),
                "phrase_candidates": len(result.phrases),
            })
        finally:
            state.close()
    elif args.command == "bot-model-check":
        if not config.bot_model_url or not config.bot_model_id:
            output({
                "configured": False,
                "reachable": False,
                "message": "请在 .env 配置 BOT_MODEL_URL 与 BOT_MODEL_ID",
            })
            return
        from .llm import ModelConfig, OpenAICompatibleModel

        model = OpenAICompatibleModel(
            ModelConfig(config.bot_model_url, config.bot_model_id, config.bot_model_key)
        )
        available = model.list_models()
        output({
            "configured": True,
            "reachable": True,
            "model_id": config.bot_model_id,
            "model_available": config.bot_model_id in available,
            "available_models": available[:100],
        })
    elif args.command in {
        "bot-reply-add",
        "bot-reply-list",
        "bot-global-reply-add",
        "bot-global-reply-list",
        "bot-presets-seed",
        "bot-phrases",
        "bot-phrase-review",
        "bot-lexicon-add",
        "bot-lexicon-list",
    }:
        state = BotState(config.bot_database)
        try:
            _dispatch_state_command(args, store, state)
        finally:
            state.close()
    else:
        online_command(args, config, store)


def _dispatch_state_command(args: argparse.Namespace, store: Store, state: BotState) -> None:
    if args.command == "bot-reply-add":
        try:
            payload = obj(json.loads(args.payload), "回复注册载荷")
        except json.JSONDecodeError as error:
            raise ArchiveError("回复注册载荷不是有效 JSON") from error
        account = local_account(store, args.account)
        group = checked_reply_group(store, account, args.group)
        option_id = state.add_reply(args.trigger, args.kind, payload, account_id=account, group_id=group)
        output({"group": group, "option_id": option_id, "kind": args.kind, "trigger": args.trigger})
    elif args.command == "bot-reply-list":
        account = local_account(store, args.account)
        group = checked_reply_group(store, account, args.group)
        output([
            {
                "id": row.option_id,
                "trigger": row.trigger_text,
                "kind": row.kind,
                "payload": row.payload,
                "usage_count": row.usage_count,
            }
            for row in state.replies_all(account, group)
        ])
    elif args.command == "bot-global-reply-add":
        try:
            payload = obj(json.loads(args.payload), "回复注册载荷")
        except json.JSONDecodeError as error:
            raise ArchiveError("回复注册载荷不是有效 JSON") from error
        option_id = state.add_global_reply(
            args.trigger, args.kind, payload, args.scenario, source="llm_scenario_reviewed"
        )
        output({
            "scope": "global",
            "option_id": option_id,
            "kind": args.kind,
            "trigger": args.trigger,
            "usage_scenario": args.scenario,
        })
    elif args.command == "bot-global-reply-list":
        output([
            {
                "id": row.option_id,
                "trigger": row.trigger_text,
                "kind": row.kind,
                "payload": row.payload,
                "usage_scenario": row.usage_scenario,
                "usage_count": row.usage_count,
            }
            for row in state.global_replies_all()
        ])
    elif args.command == "bot-presets-seed":
        ids = state.seed_preset_quick_candidates()
        output({"seeded_ids": ids, "presets": list(PRESET_QUICK_KEYS)})
    elif args.command == "bot-phrases":
        if not 1 <= args.limit <= 200:
            raise ArchiveError("短句候选条数须在 1–200 内")
        group = identifier(args.group, "目标群号")
        output(state.phrase_candidates(group, args.limit))
    elif args.command == "bot-phrase-review":
        group = identifier(args.group, "目标群号")
        state.review_phrase(group, args.phrase, args.status)
        output({"group": group, "phrase": args.phrase, "status": args.status})
    elif args.command == "bot-lexicon-add":
        account = local_account(store, args.account)
        entry = state.lexicon.upsert(
            account,
            term=args.term,
            meaning=args.meaning,
            group_id=args.group,
            aliases=args.alias,
            referent=args.referent,
            usage_hint=args.hint,
        )
        output(entry)
    elif args.command == "bot-lexicon-list":
        account = local_account(store, args.account)
        output(state.lexicon.list_entries(account, group_id=args.group, search=args.search))


def online_command(args: argparse.Namespace, config: Config, store: Store) -> None:
    client = Client(config)
    if args.command == "doctor" and config.transport == "webui":
        status = obj(client.webui("/QQLogin/CheckLoginStatus", {}))
        if status.get("isLogin") is not True:
            output({
                "online": False,
                "transport": "webui",
                "login_phase": status.get("loginPhase"),
                "version": client.webui("/base/GetNapCatVersion"),
                "message": "请在 NapCat WebUI 登录 QQ 后再同步；已有数据库保留",
            })
            return
    account = identity(client, store)
    if args.command == "contacts":
        output(contacts(client, store, account))
    elif args.command == "doctor":
        schemas = client.schemas() if config.transport == "webui" else None
        if schemas is not None:
            store.save_capabilities(account, schemas)
        output({
            "account_id": account,
            "online": True,
            "transport": config.transport,
            "version": obj(client.call("get_version_info")),
            "registered_actions": len(schemas) if schemas is not None else None,
        })
    elif args.command == "sync":
        result = Syncer(client, store).run(
            account,
            "group" if args.group else "private",
            args.group or args.friend,
            SyncOptions(args.page_size, args.pages, args.delay, args.resume, args.incremental),
        )
        output(result)


def main() -> int:
    args = parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    store: Store | None = None
    try:
        config = Config.from_env(args.env)
        store = Store(args.db or config.database)
        dispatch(args, config, store)
        return 0
    except (ArchiveError, sqlite3.Error, OSError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已停止。已提交的数据保留在数据库中。", file=sys.stderr)
        return 130
    finally:
        if store is not None:
            store.close()
