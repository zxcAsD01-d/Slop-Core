"""机器人快速回复预设候选：默认内置 hyw、nb、666，不含任何真实群聊隐私数据。"""

from __future__ import annotations

from dataclasses import dataclass

from .jsonutil import Object


@dataclass(frozen=True)
class PresetQuickCandidate:
    """单条全局快速候选的定义。"""

    key: str
    trigger: str
    kind: str
    payload: Object
    usage_scenario: str


PRESET_QUICK_CANDIDATES: tuple[PresetQuickCandidate, ...] = (
    PresetQuickCandidate(
        key="hyw",
        trigger="hyw",
        kind="direct",
        payload={"text": "hyw"},
        usage_scenario=(
            "对方发出令人一头雾水、上下文跳跃或无厘头玩梗的消息，适合用“何意味”简短吐槽时使用；"
            "正常提问、认真求助、技术排查或严肃敏感话题不适用。"
        ),
    ),
    PresetQuickCandidate(
        key="nb",
        trigger="nb",
        kind="direct",
        payload={"text": "nb"},
        usage_scenario=(
            "群友分享亮眼成果、硬核操作、通关记录或值得佩服的进展，适合简短捧场赞叹时使用；"
            "求助提问、抱怨吐槽、负面消息或严肃讨论不适用。"
        ),
    ),
    PresetQuickCandidate(
        key="666",
        trigger="666",
        kind="direct",
        payload={"text": "666"},
        usage_scenario=(
            "群友展示精彩操作、离谱巧合、整活成果或趣味反转，适合轻松起哄或附和点赞时使用；"
            "认真提问、低落倾诉或需要具体解答的场合不适用。"
        ),
    ),
)

PRESET_QUICK_KEYS: tuple[str, ...] = tuple(item.key for item in PRESET_QUICK_CANDIDATES)
