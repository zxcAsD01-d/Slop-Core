"""机器人数据库与持久化存储层（纯 Python 标准库 + SQLite3）。

包含聊天归档库（Store / schema.sql）、人物与群基础视图（foundation）、
机器人状态与快速候选注册库（BotState / presets）、串行认知记忆库（CognitionState / TopicLibrary）、
分群黑话词库（BotLexicon）、记忆净化工具（hygiene）及群组策略表（policy）。
"""

from .bot_state import BOT_SCHEMA, BotJob, BotState, ReplyOption
from .cognition_source import message_ref, scope_ref
from .cognition_state import CognitionState
from .hygiene import audit_polluted_memories, clean_polluted_memories
from .jsonutil import ArchiveError, Json, Object
from .lexicon import BotLexicon, LexiconAutoIngestor
from .presets import PRESET_QUICK_CANDIDATES, PRESET_QUICK_KEYS, PresetQuickCandidate
from .settings import BotSettings, ReplySettings
from .store import Store, plain_text, segments
from .topic_library import RecallQuery, Scope, TopicLibrary

__all__ = [
    "ArchiveError",
    "BOT_SCHEMA",
    "BotJob",
    "BotLexicon",
    "BotSettings",
    "BotState",
    "CognitionState",
    "Json",
    "LexiconAutoIngestor",
    "Object",
    "PRESET_QUICK_CANDIDATES",
    "PRESET_QUICK_KEYS",
    "PresetQuickCandidate",
    "RecallQuery",
    "ReplyOption",
    "ReplySettings",
    "Scope",
    "Store",
    "TopicLibrary",
    "audit_polluted_memories",
    "clean_polluted_memories",
    "message_ref",
    "plain_text",
    "scope_ref",
    "segments",
]
