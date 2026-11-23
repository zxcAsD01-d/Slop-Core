"""以数量与等待阈值保护门控，并将已读上下文交给认知模型判断。"""

from dataclasses import dataclass

from database.jsonutil import Object


@dataclass(frozen=True)
class AttentionDecision:
    read: bool
    reason: str


@dataclass(frozen=True)
class AttentionPolicy:
    batch_threshold: int = 8
    active_threshold: int = 4
    idle_seconds: int = 30
    max_wait_seconds: int = 120
    batch_limit: int = 32

    def decide(self, snapshot: Object, now: int) -> AttentionDecision:
        count = int(snapshot.get("pending_count", 0))
        if count <= 0:
            return AttentionDecision(False, "empty")
        if snapshot.get("mentioned"):
            return AttentionDecision(True, "mentioned")
        oldest = int(snapshot.get("oldest_at", now))
        if now - oldest >= self.max_wait_seconds:
            return AttentionDecision(True, "max_wait")
        if count >= self.batch_threshold:
            return AttentionDecision(True, "batch_count")
        last_read = int(snapshot.get("last_read_at", 0))
        if last_read and now - last_read <= self.max_wait_seconds and count >= self.active_threshold:
            return AttentionDecision(True, "active_conversation")
        if now - int(snapshot.get("last_at", now)) >= self.idle_seconds:
            return AttentionDecision(True, "idle_flush")
        return AttentionDecision(False, "model_check")
