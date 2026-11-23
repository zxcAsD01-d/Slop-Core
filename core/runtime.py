"""机器人事件识别、NapCat 收发适配与持久队列 worker。"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import re
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from aiohttp import ClientError

from database.bot_state import BotJob, BotState
from database.jsonutil import ArchiveError, Json, Object, identifier, loads, obj
from database.lexicon import LexiconAutoIngestor
from database.policy import (
    can_ambient_group,
    can_preview_group,
    can_send_group,
    cognition_groups,
    learning_access,
)
from database.settings import BotSettings
from database.store import Store, segments

from .attention import AttentionPolicy
from .autonomous import (
    AmbientDebouncer,
    AutonomousDecisionModel,
    AutonomousProactiveInitiator,
    AutonomousReplyModel,
)
from .cognition import CognitionEngine
from .cognition_models import CognitionModels
from .config import Config
from .engagement import Engagement
from .llm import ModelConfig
from .persona import HUMAN_PERSONA_RULES, PERSONA_RULES, PROMPT_VERSIONS
from .pipeline import (
    AntiDetectionGuard,
    BotDecision,
    BotPipeline,
    DecisionModel,
    ModelDecisionModel,
    ModelReply,
    RegistryDecisionModel,
    ReplyModel,
    SendBlocked,
)
from .quick_candidates import QuickCandidateSelector
from .quick_runtime import QuickBehaviorDecisionModel, QuickPlannedReply
from .selector import DecisionCache, KevSelector
from .transport import ChatTransport

if TYPE_CHECKING:
    from aiohttp import ClientSession

    from .model_runtime import ModelRuntime

LOGGER = logging.getLogger("slop-bot")


class NapCatTransport(Protocol):
    async def call(self, action: str, params: Object) -> Json: ...


def mentioned_job(event: Object, archive: Store | None = None, *, engagement: Engagement | None = None,
                  autonomous: bool = False) -> BotJob | None:
    """在已授权群识别明确 @、自主语境消息或上下文接话。"""
    if event.get("post_type") != "message" or event.get("message_type") != "group":
        return None
    account = identifier(event.get("self_id"), "事件账号")
    group = identifier(event.get("group_id"), "事件群号")
    sender = identifier(event.get("user_id"), "事件发送者")
    if sender == account:
        return None
    if archive is None or not can_preview_group(archive, account, group):
        return None
    message_id = identifier(event.get("message_id"), "事件消息 ID")
    is_mention = any(
        part.get("type") == "at"
        and str(obj(part.get("data", {}), "@ 消息段").get("qq")) == account
        for part in segments(event)
    )
    event_key = hashlib.sha256(f"{account}:{group}:{message_id}".encode()).hexdigest()
    job = BotJob(event_key, account, group, message_id, sender)
    if is_mention:
        return job
    if autonomous:
        if archive is not None and not can_ambient_group(archive, account, group):
            return None
        return replace(job, trigger='ambient')
    trigger = engagement.classify(job) if engagement is not None else ''
    return replace(job, trigger=trigger) if trigger else None


def enqueue_event(state: BotState, event: Object, kind: str, peer: str, *,
                  archive: Store | None = None, engagement: Engagement | None = None,
                  autonomous: bool = False, debouncer: AmbientDebouncer | None = None) -> None:
    if kind != "group" or str(event.get("group_id")) != peer:
        return
    job = mentioned_job(event, archive, engagement=engagement, autonomous=autonomous)
    if job is not None:
        inserted = state.enqueue(job)
        if autonomous:
            state.supersede_ambient(job.account_id, job.group_id, job.event_key)
            if debouncer is not None and inserted:
                debouncer.note(job.account_id, job.group_id, job.trigger)


class SafeBotSender:
    """只在获准群执行允许的回复操作；支持会话短暂缓存与按需拟人打字延迟。"""

    def __init__(self, transport: NapCatTransport, archive: Store | None = None, *,
                 live_since: int = 0, humanize: bool = False,
                 session_cache_ttl: float = 0.0):
        self.transport, self.archive, self.live_since = transport, archive, live_since
        self.humanize = humanize
        self.session_cache_ttl = max(0.0, float(session_cache_ttl))
        self._last_sent_at: dict[str, float] = {}
        self._session_verified_at: dict[str, float] = {}

    async def send(self, account_id: str, group_id: str, decision: BotDecision) -> str | None:
        if not can_send_group(self.archive, account_id, group_id, self.live_since):
            raise SendBlocked("该群未开启机器人真实回复")
        if self.archive is not None:
            await self._check_session(account_id)
        if decision.method == "reaction":
            if self.humanize:
                await asyncio.sleep(random.uniform(0.7, 1.5))
            try:
                await self._react(decision)
            except Exception:
                self._session_verified_at.pop(account_id, None)
                raise
            return None
        if self.humanize:
            await self._humanize_delay(group_id, decision.text)
        parts = self._message_parts(decision)
        try:
            result = await self.transport.call("send_group_msg", {"group_id": group_id, "message": parts})
        except Exception:
            self._session_verified_at.pop(account_id, None)
            raise
        if self.humanize:
            self._last_sent_at[group_id] = asyncio.get_event_loop().time()
        mid = result.get('message_id') if isinstance(result, dict) else None
        if type(mid) not in {int, str} or not re.fullmatch(r'-?[0-9]{1,30}', str(mid)) or int(str(mid)) == 0:
            raise ArchiveError('写接口未返回可核对的消息 ID')
        return str(mid)

    async def _humanize_delay(self, group_id: str, text: str) -> None:
        """拟人化打字抖动与群冷却保护，避免机械式 0ms 秒回触发风控或被识破。"""
        now = asyncio.get_event_loop().time()
        last = self._last_sent_at.get(group_id, 0.0)
        if now - last < 3.0:
            await asyncio.sleep(3.0 - (now - last))
        jitter = random.uniform(1.0, 1.8)
        typing_time = min(len(text.strip()) * 0.03, 2.7)
        await asyncio.sleep(min(jitter + typing_time, 4.5))

    async def _check_session(self, account_id: str) -> None:
        now = time.monotonic()
        if self.session_cache_ttl > 0 and now - self._session_verified_at.get(account_id, -1e9) < self.session_cache_ttl:
            return
        try:
            async with asyncio.timeout(5):
                if isinstance(self.transport, ChatTransport):
                    online = (await self.transport.login_status()).get('isLogin')
                else:
                    online = obj(await self.transport.call('get_status', {})).get('online')
                if online is not True:
                    self._session_verified_at.pop(account_id, None)
                    raise SendBlocked('QQ 未确认在线，已跳过发送')
                login = obj(await self.transport.call('get_login_info', {}))
        except SendBlocked:
            raise
        except (ArchiveError, ClientError, OSError, ValueError) as error:
            self._session_verified_at.pop(account_id, None)
            raise SendBlocked(f'QQ 会话检查失败，已跳过发送：{type(error).__name__}') from error
        if str(login.get('user_id')) != account_id:
            self._session_verified_at.pop(account_id, None)
            raise SendBlocked('当前 QQ 与任务账号不符，已跳过发送')
        self._session_verified_at[account_id] = time.monotonic()

    async def _react(self, decision: BotDecision) -> None:
        message_id = self._message_id(decision.target_message_id, "表情回应消息 ID")
        emoji_id = self._decimal(decision.payload.get("emoji_id"), "表情回应 ID", 10)
        await self.transport.call("set_msg_emoji_like", {"message_id": message_id,
                                                          "emoji_id": emoji_id})

    def _message_parts(self, decision: BotDecision) -> list[Object]:
        if decision.method not in {"direct", "quote", "face", "sticker"}:
            raise ArchiveError("机器人回复类型无效")
        parts: list[Object] = []
        if decision.method == "quote":
            parts.append({"type": "reply", "data": {"id": self._message_id(
                decision.target_message_id, "引用消息 ID")}})
        if decision.target_user_id:
            parts.append({"type": "at", "data": {"qq": self._decimal(
                decision.target_user_id, "@ 目标 QQ", 20)}})
        text = decision.text or str(decision.payload.get("text", ""))
        if text.strip():
            parts.append({"type": "text", "data": {"text": text[:2000]}})
        if decision.method == "face":
            face_id = self._decimal(decision.payload.get("id"), "QQ 表情 ID", 4)
            if int(face_id) > 1000:
                raise ArchiveError("QQ 表情 ID 超出支持范围")
            parts.append({"type": "face", "data": {"id": face_id}})
        elif decision.method == "sticker":
            parts.append(self._sticker(decision.payload))
        if not parts:
            raise ArchiveError("机器人拒绝发送空消息")
        return parts

    @classmethod
    def _sticker(cls, payload: Object) -> Object:
        emoji_id = cls._safe_token(payload.get("emoji_id"), "商城表情 ID")
        package_id = cls._safe_token(payload.get("emoji_package_id"), "商城表情包 ID")
        key = cls._safe_token(payload.get("key"), "商城表情 key")
        summary = payload.get("summary", "[贴图]")
        if not isinstance(summary, str) or len(summary) > 80:
            raise ArchiveError("商城表情描述无效")
        return {"type": "mface", "data": {"emoji_id": emoji_id,
                "emoji_package_id": package_id, "key": key, "summary": summary}}

    @staticmethod
    def _safe_token(value: Json, label: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value):
            raise ArchiveError(f"{label}格式无效")
        return value

    @staticmethod
    def _message_id(value: Json, label: str) -> str:
        if type(value) not in {int, str} or not re.fullmatch(r'-?[0-9]{1,30}', str(value)) or int(str(value)) == 0:
            raise ArchiveError(f"{label}格式无效")
        return str(value)

    @staticmethod
    def _decimal(value: Json, label: str, max_length: int) -> str:
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ArchiveError(f"{label}格式无效")
        result = str(value)
        if not result.isdecimal() or not 1 <= len(result) <= max_length:
            raise ArchiveError(f"{label}格式无效")
        return result


class HttpBotTransport:
    def __init__(self, http: ClientSession, config: Config):
        self.http, self.config = http, config

    async def call(self, action: str, params: Object) -> Json:
        if action not in {"get_login_info", "get_status", "send_group_msg", "set_msg_emoji_like"}:
            raise ArchiveError("机器人调用了未授权的 NapCat 操作")
        headers = {"Accept": "application/json"}
        if self.config.token:
            headers["Authorization"] = "Bearer " + self.config.token
        async with self.http.post(self.config.url + "/" + action, json=params,
                                  headers=headers, allow_redirects=False) as response:
            if response.status != 200:
                raise ArchiveError(f"{action} 请求失败，HTTP {response.status}")
            result = obj(loads(await response.text()), "OneBot 响应")
        if result.get("status") != "ok" or result.get("retcode") != 0:
            raise ArchiveError(f"{action} 业务失败：{str(result.get('wording') or result.get('message') or '未提供原因')[:200]}")
        return result.get("data")


async def run_worker(archive: Store, state: BotState, config: Config,
                     runtime: ModelRuntime, send_enabled: bool, wakeup: asyncio.Event,
                     engagement: Engagement | None = None, *,
                     debouncer: AmbientDebouncer | None = None) -> None:
    """串行学习及回复，不重试结果不确定的发送。"""
    from aiohttp import ClientSession, ClientTimeout

    model = runtime if runtime.model is not None else None
    prompts = PROMPT_VERSIONS[config.bot_prompt_version]
    baseline_reply = ModelReply(model, prompts) if model is not None else None
    reply_model: ReplyModel | None = baseline_reply
    selector = (KevSelector(ModelConfig(config.bot_decision_url, config.bot_decision_id,
                                        config.bot_decision_key, timeout=4,
                                        checkpoint=config.bot_decision_checkpoint), prompt_version=prompts.version)
                if config.bot_decision_url else None)
    cache = DecisionCache(state, ('decision-v3', config.bot_prompt_version,
                                  config.bot_decision_url, config.bot_decision_id, config.bot_decision_checkpoint,
                                  config.bot_model_url, config.bot_model_id, config.bot_model_checkpoint))
    async with ClientSession(timeout=ClientTimeout(total=90)) as http:
        if send_enabled:
            transport: NapCatTransport = ChatTransport(http, config, replay_rejected_writes=False)
            sender: SafeBotSender | None = SafeBotSender(
                transport, archive, live_since=config.bot_live_since,
                humanize=config.bot_humanize_delay, session_cache_ttl=30.0)
        else:
            sender = None
        is_autonomous = config.bot_reply_engine == 'autonomous'
        active_debouncer = (debouncer or AmbientDebouncer()) if is_autonomous else None
        persona_rules = HUMAN_PERSONA_RULES if prompts.version == 'human-v1' else PERSONA_RULES
        if is_autonomous:
            decision_model: DecisionModel = (
                AutonomousDecisionModel(model, selector=selector, cache=cache)
                if (model is not None or selector is not None) else RegistryDecisionModel())
            reply_model = AutonomousReplyModel(model, selector=selector) if model is not None else None
        else:
            decision_model = (
                ModelDecisionModel(model, prompts.decision, selector=selector, cache=cache,
                                   persona_rules=persona_rules, clean_input=prompts.version == 'human-v1')
                if model is not None else RegistryDecisionModel())
            if config.bot_reply_engine == 'quick':
                decision_model = QuickBehaviorDecisionModel(
                    decision_model, QuickCandidateSelector(selector) if selector is not None else None)
                if model is not None and baseline_reply is not None:
                    reply_model = QuickPlannedReply(baseline_reply, model)
        anti_detection = (
            AntiDetectionGuard()
            if (is_autonomous or config.bot_prompt_version == 'human-v1' or config.bot_humanize_delay)
            else None
        )
        acct_row = archive.db.execute("SELECT account_id FROM accounts LIMIT 1").fetchone()
        learned = learning_access(archive).get(str(acct_row[0]), frozenset()) if acct_row is not None else frozenset()
        pipeline = BotPipeline(archive, state, decision_model,
                               reply_model, sender, learned,
                               live_since=config.bot_live_since, engagement=engagement,
                               settings=BotSettings(state.cognition),
                               anti_detection=anti_detection,
                               autonomous=is_autonomous,
                               kev_selector=selector)
        proactive = AutonomousProactiveInitiator(model, selector=selector) if (is_autonomous and model is not None) else None
        lexicon_ingestor = LexiconAutoIngestor() if model is not None else None
        cognition = CognitionEngine(archive, state, CognitionModels(model, compact=True) if model else None,
                                    AttentionPolicy(batch_limit=8))
        LOGGER.info("机器人 worker 已启动；发送=%s，拟人延迟=%s，模型=%s，引擎=%s",
                    "启用" if send_enabled else "关闭",
                    "开启" if config.bot_humanize_delay else "极速0延迟",
                    runtime.status()["model_id"] or "未配置", config.bot_reply_engine)
        last_live_at = 0.0
        last_proactive_at = 0.0
        last_lexicon_ingest_at = time.monotonic() - 555.0
        lexicon_group_cursor = 0
        cognition_grace = 2.0
        grace_seconds = 20.0
        while True:
            wakeup.clear()
            if active_debouncer is not None and state.queued_entries(1):
                last_live_at = time.monotonic()
            replied = (await _run_reply_jobs(state, pipeline, cognition, debouncer=active_debouncer)
                       if active_debouncer is not None else await _run_reply_jobs(state, pipeline, cognition))
            if replied:
                last_live_at = time.monotonic()
            if active_debouncer is not None:
                if _live_chat_busy(state, last_live_at, grace_seconds=cognition_grace):
                    learned_tick = False
                else:
                    learned_tick = await cognition.tick(should_yield=lambda: bool(state.queued_entries(1)))
            else:
                learned_tick = await cognition.tick()
            proactive_sent = False
            if (proactive is not None and not replied and not learned_tick
                    and not _live_chat_busy(state, last_live_at, grace_seconds=grace_seconds)):
                mono_now = time.monotonic()
                if mono_now - last_proactive_at >= 60.0:
                    last_proactive_at = mono_now
                    acct_row = archive.db.execute("SELECT account_id FROM accounts LIMIT 1").fetchone()
                    if acct_row is not None:
                        try:
                            proactive_sent = await proactive.tick(
                                archive, state, str(acct_row[0]), sender, anti_detection,
                                send_enabled=send_enabled, live_since=config.bot_live_since,
                            )
                            if proactive_sent:
                                last_live_at = time.monotonic()
                        except Exception as error:
                            LOGGER.warning("主动发起话题检查异常：%s", type(error).__name__)
            if (lexicon_ingestor is not None and model is not None and not replied and not learned_tick
                    and not proactive_sent and not _live_chat_busy(state, last_live_at, grace_seconds=grace_seconds)):
                mono_now = time.monotonic()
                if mono_now - last_lexicon_ingest_at >= 600.0:
                    last_lexicon_ingest_at = mono_now
                    acct_row = archive.db.execute("SELECT account_id FROM accounts LIMIT 1").fetchone()
                    if acct_row is not None:
                        aid = str(acct_row[0])
                        groups = sorted(cognition_groups(archive, aid))
                        if groups:
                            gid = groups[lexicon_group_cursor % len(groups)]
                            lexicon_group_cursor += 1
                            try:
                                res = await lexicon_ingestor.ingest_group(
                                    archive, state.lexicon, aid, gid, model,
                                    should_yield=lambda: bool(state.queued_entries(1)),
                                )
                                if res.get('added'):
                                    LOGGER.info("群 %s 自动入库 %d 条黑话/群梗：%s",
                                                gid, len(res['added']),
                                                '、'.join(str(x['term']) for x in res['added']))
                            except Exception as error:
                                LOGGER.warning("自动入库群梗检查异常：%s", type(error).__name__)
            if not replied and not learned_tick and not proactive_sent:
                wait_candidates = [5.0]
                if active_debouncer is not None:
                    wait_for = _next_debounce_wait(state, active_debouncer)
                    if wait_for is not None:
                        wait_candidates.append(max(0.05, wait_for))
                    if last_live_at > 0:
                        rem_grace = cognition_grace - (time.monotonic() - last_live_at)
                        if rem_grace > 0:
                            wait_candidates.append(max(0.05, rem_grace))
                timeout = min(wait_candidates)
                try:
                    await asyncio.wait_for(wakeup.wait(), timeout=timeout)
                except TimeoutError:
                    pass


def _live_chat_busy(state: BotState, last_live_at: float, *,
                    grace_seconds: float = 20.0, now: float | None = None) -> bool:
    """实时群聊正在聚合等待或刚发生互动后的宽限期内暂缓后台认知，避免抢占推理卡顿。"""
    if state.queued_entries(1):
        return True
    if last_live_at <= 0:
        return False
    ts = time.monotonic() if now is None else now
    return (ts - last_live_at) < grace_seconds


def _has_ready_reply(state: BotState, cognition: CognitionEngine, debouncer: AmbientDebouncer) -> bool:
    for job, created_at in state.queued_entries(20):
        if cognition.ready(job, realtime=True) and debouncer.remaining(job, created_at) <= 0:
            return True
    return False


def _next_debounce_wait(state: BotState, debouncer: AmbientDebouncer) -> float | None:
    waits = [debouncer.remaining(job, created_at) for job, created_at in state.queued_entries(20)]
    return min(waits) if waits else None


async def _run_reply_jobs(state: BotState, pipeline: BotPipeline, cognition: CognitionEngine, *,
                          debouncer: AmbientDebouncer | None = None) -> bool:
    processed = False
    entries = state.queued_entries(20) if debouncer is not None else [(job, 0) for job in state.queued(20)]
    for job, created_at in entries:
        if not cognition.ready(job, realtime=True):
            continue
        if debouncer is not None and debouncer.remaining(job, created_at) > 0:
            continue
        if debouncer is not None:
            debouncer.consume(job.account_id, job.group_id)
        processed = True
        try:
            status = await pipeline.process(job)
            LOGGER.info("机器人任务完成：%s", status)
        except Exception as error:
            LOGGER.exception("机器人任务失败：%s", type(error).__name__)
    return processed


def build_learner(model_url: str, model_id: str, model_key: str):
    if not model_url or not model_id:
        raise ArchiveError("请先在 .env 中配置 BOT_MODEL_URL 和 BOT_MODEL_ID")
    from .llm import ModelConfig, OpenAICompatibleModel
    from .pipeline import ModelDialogueLearner

    return ModelDialogueLearner(OpenAICompatibleModel(ModelConfig(model_url, model_id, model_key)))
