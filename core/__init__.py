"""机器人运行核心包。

提供事件接入与异步调度（events / runtime）、统一上下文构建（context）、
多引擎决策与回复管线（pipeline / quick_* / autonomous）、串行认知记忆引擎（cognition）、
本地模型与 Kev 决策客户端（llm / selector）及 OneBot 11 / NapCat 通信适配（client / transport / sync）。
"""

from .config import Config
from .context import BotContext, ContextBuilder, ContextMessage
from .llm import ModelConfig, ModelError, OpenAICompatibleModel
from .persona import PROMPT_VERSIONS, BotIdentity
from .pipeline import AntiDetectionGuard, BotDecision, BotPipeline
from .quick_candidates import QuickCandidate, QuickCandidateSelector, quick_candidates
from .selector import DecisionCache, KevSelector
from .tuning import DEFAULT_THRESHOLDS, RoutingThresholds

__all__ = [
    "AntiDetectionGuard",
    "BotContext",
    "BotDecision",
    "BotIdentity",
    "BotPipeline",
    "Config",
    "ContextBuilder",
    "ContextMessage",
    "DEFAULT_THRESHOLDS",
    "DecisionCache",
    "KevSelector",
    "ModelConfig",
    "ModelError",
    "OpenAICompatibleModel",
    "PROMPT_VERSIONS",
    "QuickCandidate",
    "QuickCandidateSelector",
    "RoutingThresholds",
    "quick_candidates",
]
