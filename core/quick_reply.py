"""可选的模板回复适配器；只返回 BotDecision，不持有 QQ 发送器。"""

import asyncio
import re
from collections.abc import Sequence

from database.bot_state import ReplyOption
from database.jsonutil import ArchiveError, loads, obj

from .context import BotContext
from .persona import reply_prompt
from .pipeline import BotDecision, ContextModel, _complete_validated
from .quick_candidates import (
    QuickCandidate,
    QuickCandidateSelector,
    candidate_input,
    resolve_candidate,
)

GENERATION_RULES = (
    '使用 quick_behavior_plan 接当前话题，模板只规定基础行为，不提供事实。'
    '只输出回复正文，不写 JSON、代码围栏、解释或角色标签。'
    '不适合回复或无法支持所选立场时，只输出【忽略】。'
    '填充模板的意思即可，不必照抄句式；不得保留花括号空位。'
    '正文不要包含 @号码、引用控制符、角色名或模板标签，交互目标由程序绑定。'
    '只回复一句短话，最多 80 字；不能编造理由、赞同错误事实或为反驳而反驳。'
)
_UNFILLED = ('{answer}', '{point}', '{reason}', '{question}')


def _envelope_text(raw: str) -> str:
    value = obj(loads(raw), '模板回复')
    if value == {'ignore': True} and type(value.get('ignore')) is bool:
        return ''
    text = value.get('text')
    if set(value) != {'text'} or not isinstance(text, str) or not text.strip():
        raise ArchiveError('模板回复封装只能包含正文或忽略，不能提供交互目标')
    return text


def _reply_text(raw: str) -> str:
    value = raw.strip()
    if value == '【忽略】':
        return ''
    if value.startswith(('[', '```', '<think>', '<tool')) or value in {'null', 'true', 'false'}:
        raise ArchiveError('模板回复包含无效的结构化输出')
    text = _envelope_text(value) if value.startswith('{') else value
    if (len(text) > 80 or (not text and not value.startswith('{'))
            or any(slot in text for slot in _UNFILLED) or re.search(r'@[0-9]+', text) or '[CQ:' in text):
        raise ArchiveError('模板回复须为有效的短文本，且不能自带交互目标或未填空位')
    return text.strip()


async def reply_from_candidate(model: ContextModel, context: BotContext, candidate: QuickCandidate,
                               options: Sequence[ReplyOption] = ()) -> BotDecision:
    trusted = resolve_candidate(context, candidate.candidate_id)
    if candidate != trusted:
        raise ArchiveError('模板候选内容或交互目标与当前上下文不符')
    if trusted.intent == 'ignore':
        return BotDecision('ignore')
    model_input = candidate_input(context, options)
    del model_input['quick_candidates']
    model_input['quick_behavior_plan'] = trusted.as_json()
    raw = await _complete_validated(model, 'reply', reply_prompt(GENERATION_RULES), model_input, _reply_text)
    text = _reply_text(raw)
    if not text:
        return BotDecision('ignore')
    return BotDecision('quote' if trusted.interaction == 'quote' else 'direct',
                       target_user_id=trusted.target_user_id, target_message_id=trusted.target_message_id, text=text)


class QuickBehaviorReply:
    def __init__(self, selector: QuickCandidateSelector, model: ContextModel):
        self.selector, self.model = selector, model

    async def reply(self, context: BotContext, options: Sequence[ReplyOption]) -> BotDecision:
        selection = await asyncio.to_thread(self.selector.select, context, options)
        return await reply_from_candidate(self.model, context, selection.candidate, options)
