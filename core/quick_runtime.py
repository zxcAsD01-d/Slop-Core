"""可选 quick 引擎；规划与生成按请求绑定，失败显式降级 baseline。"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import replace

from database.bot_state import ReplyOption
from database.jsonutil import ArchiveError, Object, obj

from .cache import cache_digest
from .context import BotContext
from .pipeline import (
    BotDecision,
    ContextModel,
    DecisionModel,
    ModelDecisionModel,
    ModelReply,
)
from .quick_candidates import (
    QuickCandidate,
    QuickCandidateSelector,
    candidate_input,
    resolve_candidate,
)
from .quick_reply import reply_from_candidate

LOGGER = logging.getLogger(__name__)


def _diagnostic(decision: BotDecision, status: str, *, stage: str = '', error: str = '') -> BotDecision:
    details: Object = {'status': status, 'engine': 'quick'}
    if stage:
        details.update({'stage': stage, 'error': error})
    return replace(decision, payload={**decision.payload, 'quick_behavior_diagnostic': details})


def _trusted_plan(context: BotContext, plan: Object) -> QuickCandidate:
    candidate_id = plan.get('id')
    if not isinstance(candidate_id, str):
        raise ArchiveError('快速行为计划缺少有效 ID')
    candidate = resolve_candidate(context, candidate_id)
    if cache_digest(plan) != cache_digest(candidate.as_json()):
        raise ArchiveError('快速行为计划与当前上下文或目标不符')
    return candidate


class QuickBehaviorDecisionModel:
    def __init__(self, base: DecisionModel, selector: QuickCandidateSelector | None):
        self.base, self.selector = base, selector
        if isinstance(base, ModelDecisionModel) and base.selector is not None and selector is not None:
            selector.silence_threshold = max(selector.silence_threshold, base.thresholds.silence)
            if base.selector.config.normalized_url() == selector.selector.config.normalized_url():
                selector.selector.backoff = base.selector.backoff

    async def decide(self, context: BotContext, options: Sequence[ReplyOption]) -> BotDecision:
        decision = await self.base.decide(context, options)
        if decision.method != 'llm' or decision.reply_length != 'short' or decision.option_id:
            return decision
        if self.selector is None:
            LOGGER.warning('快速行为选择器未配置，回退 baseline')
            return _diagnostic(decision, 'fallback', stage='selection', error='selector_unconfigured')
        try:
            selection = await asyncio.to_thread(self.selector.select, context, options)
            candidate = _trusted_plan(context, selection.candidate.as_json())
            if selection.input_fingerprint != cache_digest(candidate_input(context, options)):
                raise ArchiveError('快速行为选择使用了不同的上下文或注册项')
        except (ArchiveError, OSError, ValueError) as error:
            LOGGER.warning('快速行为选择失败，回退 baseline：%s', type(error).__name__)
            return _diagnostic(decision, 'fallback', stage='selection', error=type(error).__name__)
        planned = replace(decision, method='ignore' if candidate.intent == 'ignore' else 'llm',
                          payload={**decision.payload, 'quick_behavior_plan': candidate.as_json(),
                                   'quick_behavior_selection': selection.as_json()})
        status = 'handoff' if candidate.intent == 'llm' else 'ignored' if candidate.intent == 'ignore' else 'selected'
        return _diagnostic(planned, status)


class QuickPlannedReply:
    def __init__(self, base: ModelReply, model: ContextModel):
        self.base, self.model = base, model

    async def reply(self, context: BotContext, options: Sequence[ReplyOption]) -> BotDecision:
        return await self.base.reply(context, options)

    async def reply_for_decision(self, context: BotContext, options: Sequence[ReplyOption],
                                 decision: BotDecision, limit: int) -> BotDecision:
        if decision.reply_length == 'long' and context.trigger == 'mention':
            return await self.base.reply_for(context, options, 'long', limit)
        plan = decision.payload.get('quick_behavior_plan')
        if plan is None:
            return await self._baseline(context, options, decision, limit)
        try:
            candidate = _trusted_plan(context, obj(plan, '快速行为计划'))
            response = (None if candidate.intent == 'llm' else
                        await reply_from_candidate(self.model, context, candidate, options))
        except (ArchiveError, OSError, ValueError) as error:
            LOGGER.warning('快速行为生成失败，回退 baseline：%s', type(error).__name__)
            decision = _diagnostic(decision, 'fallback', stage='generation', error=type(error).__name__)
            return await self._baseline(context, options, decision, limit)
        if response is None:
            return await self._baseline(context, options, decision, limit)
        response = replace(response, payload={**decision.payload, **response.payload})
        return _diagnostic(response, 'ignored' if response.method == 'ignore' else 'generated')

    async def _baseline(self, context: BotContext, options: Sequence[ReplyOption],
                        decision: BotDecision, limit: int) -> BotDecision:
        response = await self.base.reply_for(context, options, 'short', limit)
        return replace(response, payload={**decision.payload, **response.payload})
