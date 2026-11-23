"""运行固定的只读探测；模型只接收合成样例。"""

import asyncio
import sqlite3
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace

from aiohttp import ClientError, ClientSession, ClientTimeout

from database.jsonutil import ArchiveError, Object, loads, obj

from .config import Config
from .llm import ModelConfig, OpenAICompatibleModel
from .selector import KevSelector
from .transport import ChatTransport

DIAGNOSTIC_HEADER = 'X-NapChat-Diagnostic'
PROBE_PROMPT = '你正在执行本机健康检查。请只输出一个 JSON 对象，格式为 {"ok":true}。不要输出其他内容。'


def result(name: str, state: str, detail: str, started: float | None = None) -> Object:
    return {'name': name, 'state': state, 'detail': detail,
            'latency_ms': round((time.monotonic() - started) * 1000) if started is not None else None}


def database_check(name: str, db: sqlite3.Connection, table: str) -> Object:
    started = time.monotonic()
    try:
        db.execute(f'SELECT 1 FROM {table} LIMIT 1').fetchone()
        journal = db.execute('PRAGMA journal_mode').fetchone()[0]
        return result(name, 'ok', f'核心表可读；SQLite {str(journal).upper()}', started)
    except sqlite3.Error as error:
        return result(name, 'fail', f'数据库读取失败（{type(error).__name__}）', started)


async def check(name: str, run: Callable[[], Awaitable[str]]) -> Object:
    started = time.monotonic()
    try:
        return result(name, 'ok', await run(), started)
    except (ArchiveError, ClientError, OSError, ValueError) as error:
        detail = str(error) if isinstance(error, ArchiveError) else f'连接失败（{type(error).__name__}）'
        return result(name, 'fail', detail, started)


async def napcat_check(config: Config, account: str) -> str:
    try:
        async with asyncio.timeout(6), ClientSession(timeout=ClientTimeout(total=5)) as http:
            transport = ChatTransport(http, config)
            if config.transport == 'webui':
                if (await transport.login_status()).get('isLogin') is not True:
                    raise ArchiveError('QQ 未在线，请检查 NapCat 登录状态')
                login = await transport.call('get_login_info', {})
            else:
                if obj(await transport.call('get_status', {})).get('online') is not True:
                    raise ArchiveError('QQ 未在线，请检查 NapCat 登录状态')
                login = await transport.call('get_login_info', {})
    except (ArchiveError, ClientError, OSError) as error:
        if type(error) is ArchiveError and str(error) == 'QQ 未在线，请检查 NapCat 登录状态':
            raise
        raise ArchiveError(f'NapCat 探测失败（{type(error).__name__}）') from error
    if str(obj(login).get('user_id')) != account:
        raise ArchiveError('登录账号与当前归档账号不匹配')
    return 'QQ 在线，登录账号与归档一致'


async def model_checks(config: ModelConfig | None) -> list[Object]:
    names = ('模型列表与 ID', '实际模型推理')
    if config is None:
        return [result(name, 'skip', '未配置本地模型') for name in names]
    model = OpenAICompatibleModel(replace(config, timeout=8))

    async def listing() -> str:
        models = await asyncio.to_thread(model.list_models)
        if config.model not in models:
            raise ArchiveError('接口可达，所配置的模型 ID 不在列表中')
        return f'模型 ID 匹配；接口返回 {len(models)} 个模型'

    async def completion() -> str:
        raw = await asyncio.to_thread(model.complete_task, 'decision', PROBE_PROMPT, {'probe': 'diagnostics'})
        if obj(loads(raw)).get('ok') is not True:
            raise ArchiveError('推理已返回，但未通过 JSON 结构校验')
        return '合成请求已完成，JSON 校验通过'

    listing_result = await check(names[0], listing)
    completion_result = (await check(names[1], completion) if listing_result['state'] == 'ok'
                         else result(names[1], 'skip', '先修复模型列表或模型 ID'))
    return [listing_result, completion_result]


async def decision_checks(config: ModelConfig | None) -> list[Object]:
    if config is None:
        return [result('Kev 决策与前缀缓存', 'skip', '未配置 Kev；由生成模型处理决策')]
    selector = KevSelector(config)

    async def probe() -> str:
        before = await asyncio.to_thread(selector.status)
        sample: Object = {'probe': 'NapChat', 'run': str(time.time_ns()), 'case': '收到确认后才能出发。当前没有确认。'}
        choices: Object = {'WAIT': '等确认', 'NOW': '立即出发'}
        for question in ('应该等待确认还是立即出发？', '下一步先等确认还是先出发？'):
            chosen, _ = await asyncio.to_thread(selector.choice, sample, question, choices)
            if chosen != 'WAIT':
                raise ArchiveError('接口可用，但合成决策的结果不符合预期')
        after = await asyncio.to_thread(selector.status)
        hits_before, hits_after = (obj(item.get('prefix_cache')).get('hits') for item in (before, after))
        if type(hits_before) is not int or type(hits_after) is not int or hits_after <= hits_before:
            raise ArchiveError('合成决策成功，未观测到重复状态的前缀命中')
        return f'用例通过，同前缀换问题后命中；累计 {hits_after} 次命中'

    return [await check('Kev 决策与前缀缓存', probe)]
