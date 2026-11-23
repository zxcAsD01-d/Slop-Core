"""路由置信阈值定义与决策门控辅助函数。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from database.jsonutil import ArchiveError

from .cache import cache_digest


@dataclass(frozen=True)
class RoutingThresholds:
    """Kev 快捷路由、长答与静默判断的置信度门槛。"""

    shortcut: float = 0.90
    llm: float = 0.80
    silence: float = 0.97

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in asdict(self).values()):
            raise ArchiveError("路由阈值必须为 [0,1] 内的有限数字")

    @property
    def revision(self) -> str:
        return cache_digest(dict(asdict(self)))


DEFAULT_THRESHOLDS = RoutingThresholds()


def route_with_thresholds(choice: str, confidence: float, policy: RoutingThresholds) -> str:
    """按置信度阈值决定采用快捷项、长答、静默还是回退到默认生成模型。"""
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ArchiveError("路由概率必须为 [0,1] 内的有限数字")
    if choice == "SILENCE" and confidence >= policy.silence:
        return "SILENCE"
    if choice.startswith("R") and choice[1:].isdecimal() and confidence >= policy.shortcut:
        return choice
    if choice == "GENERATE_LONG" and confidence >= policy.llm:
        return choice
    return "GENERATE"
