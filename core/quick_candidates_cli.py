"""python -m core.quick_candidates_cli --help"""

import argparse
import asyncio
import json
import os

from database.jsonutil import ArchiveError, Object

from .context import BotContext, ContextMessage
from .llm import ModelConfig, OpenAICompatibleModel
from .pipeline import BotDecision
from .quick_candidates import (
    TEMPLATE_VERSION,
    QuickCandidateSelector,
    candidate_input,
    quick_candidates,
    resolve_candidate,
)
from .quick_reply import reply_from_candidate
from .selector import KevSelector


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description='基础行为快速候选预览；仅可调用本地模型，没有 QQ 发送功能')
    result.add_argument('--text', required=True, help='预览用当前消息；完整上下文请使用 Python API')
    result.add_argument('--account', default='10000')
    result.add_argument('--peer', default='100001')
    result.add_argument('--sender', default='20000')
    result.add_argument('--message', default='1')
    result.add_argument('--kind', choices=('group', 'private'), default='group')
    result.add_argument('--trigger', choices=('mention', 'quote_bot', 'followup'), default='mention')
    choice = result.add_mutually_exclusive_group()
    choice.add_argument('--candidate', help='手工选择，如 disagree.mention；缺省只列出候选')
    choice.add_argument('--select', action='store_true', help='请求本地 Kev 选择一个候选')
    result.add_argument('--threshold', type=float, default=.9)
    result.add_argument('--generate', action='store_true', help='为选定模板调用本地 LLM 填正文，仅预览')
    result.add_argument('--decision-url', default=os.getenv('BOT_DECISION_URL') or 'http://127.0.0.1:17863/v1')
    result.add_argument('--decision-id', default=os.getenv('BOT_DECISION_ID') or 'kev-latest')
    result.add_argument('--decision-checkpoint', default=os.getenv('BOT_DECISION_CHECKPOINT', ''))
    result.add_argument('--model-url', default=os.getenv('BOT_MODEL_URL', ''))
    result.add_argument('--model-id', default=os.getenv('BOT_MODEL_ID', ''))
    result.add_argument('--model-checkpoint', default=os.getenv('BOT_MODEL_CHECKPOINT', ''))
    return result


def _context(args: argparse.Namespace) -> BotContext:
    incoming = ContextMessage(args.peer, args.message, args.sender, '预览发言人', 0, args.text,
                              ('incoming',), args.account, args.kind, reply_trigger=args.text)
    return BotContext(args.account, args.peer, incoming, (incoming,), (), (), (),
                      kind=args.kind, trigger=args.trigger)


async def run(args: argparse.Namespace) -> Object:
    if args.generate and not (args.candidate or args.select):
        raise ArchiveError('--generate 需要 --candidate 或 --select')
    if args.generate and args.candidate != 'ignore' and not (args.model_url and args.model_id):
        raise ArchiveError('--generate 需要配置 --model-url 和 --model-id，或对应的 BOT_MODEL_URL/ID 环境变量')
    context = _context(args)
    rows = quick_candidates(context)
    result: Object = {'template_version': TEMPLATE_VERSION, 'input_mode': 'synthetic_preview',
                      'send_authorized': False, 'qq_writes': False, 'candidates': [row.as_json() for row in rows]}
    candidate = resolve_candidate(context, args.candidate) if args.candidate else None
    if args.select:
        config = ModelConfig(args.decision_url, args.decision_id, os.getenv('BOT_DECISION_KEY', ''),
                             checkpoint=args.decision_checkpoint)
        selector = QuickCandidateSelector(KevSelector(config), threshold=args.threshold, cache_enabled=False)
        selection = await asyncio.to_thread(selector.select, context)
        result['selection'] = selection.as_json()
        candidate = selection.candidate
    if candidate is not None:
        result['selected_candidate'] = candidate.as_json()
        result['llm_input'] = {**candidate_input(context), 'quick_behavior_plan': candidate.as_json()}
    if args.generate and candidate is not None:
        if candidate.intent == 'ignore':
            result['preview_decision'] = BotDecision('ignore').as_json()
            return result
        config = ModelConfig(args.model_url, args.model_id, os.getenv('BOT_MODEL_KEY', ''),
                             checkpoint=args.model_checkpoint)
        model = OpenAICompatibleModel(config, cache_enabled=False)
        decision = await reply_from_candidate(model, context, candidate)
        result['preview_decision'] = decision.as_json()
    return result


def main() -> None:
    args = parser().parse_args()
    try:
        result = asyncio.run(run(args))
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))
    except (ArchiveError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == '__main__':
    main()
