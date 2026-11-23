"""后台探测模型列表，记录机器人实际推理调用。"""

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import replace

from database.jsonutil import ArchiveError, Json, Object

from .llm import ModelConfig, OpenAICompatibleModel

LOGGER = logging.getLogger(__name__)


class ModelRuntime:
    def __init__(self, config: ModelConfig | None):
        self.model = OpenAICompatibleModel(config) if config else None
        self.probe_client = OpenAICompatibleModel(replace(config, timeout=4)) if config else None
        self.lock = threading.Lock()
        self.probe: Object = {"state": "checking" if config else "unconfigured",
                              "checked_at": 0, "latency_ms": None, "error": ""}
        self.active = 0
        self.completed = 0
        self.failed = 0
        self.last_inference: Object | None = None

    def cache_identity(self) -> list[Json]:
        return self.model.cache_identity() if self.model else []

    async def maintain(self) -> None:
        if self.probe_client is None:
            return
        while True:
            await self.check()
            await asyncio.sleep(20)

    async def check(self) -> None:
        if self.probe_client is None:
            return
        started = time.monotonic()
        try:
            models = await asyncio.to_thread(self.probe_client.list_models)
            found = self.probe_client.config.model in models
            state, error = ("ready", "") if found else ("missing", "模型列表中未找到指定模型")
        except (ArchiveError, OSError, ValueError) as failure:
            state, error = "unavailable", str(failure) if isinstance(failure, ArchiveError) else "模型连接或响应失败"
            LOGGER.debug("模型探测失败：%s", type(failure).__name__)
        self.probe = {"state": state, "checked_at": int(time.time()),
                      "latency_ms": round((time.monotonic() - started) * 1000), "error": error}

    def complete(self, system_prompt: str, context: Object) -> str:
        return self.complete_task(str(context.get('model_task', 'reply')), system_prompt, context)

    def complete_task(self, task: str, system_prompt: str, context: Object) -> str:
        return self._complete_task(task, system_prompt, context, None)

    def complete_validated_task(self, task: str, system_prompt: str, context: Object,
                                validate: Callable[[str], object]) -> str:
        return self._complete_task(task, system_prompt, context, validate)

    def _complete_task(self, task: str, system_prompt: str, context: Object,
                       validate: Callable[[str], object] | None) -> str:
        if self.model is None:
            raise ArchiveError("模型未配置")
        started = time.monotonic()
        with self.lock:
            self.active += 1
        error = ""
        try:
            if validate is not None:
                return self.model.complete_validated_task(task, system_prompt, context, validate)
            return self.model.complete_task(task, system_prompt, context)
        except Exception as failure:
            error = str(failure) if isinstance(failure, ArchiveError) else "推理请求失败"
            raise
        finally:
            with self.lock:
                self.active -= 1
                self.completed += int(not error)
                self.failed += int(bool(error))
                self.last_inference = {"at": int(time.time()), "ok": not error, "error": error,
                                       "task": task,
                                       "latency_ms": round((time.monotonic() - started) * 1000)}

    def status(self) -> Object:
        with self.lock:
            return {**self.probe, "model_id": self.model.config.model if self.model else "",
                    "checkpoint": self.model.config.checkpoint if self.model else "",
                    "active": self.active, "completed": self.completed, "failed": self.failed,
                    "last_inference": self.last_inference,
                    "completion_cache": self.model.cache.stats() if self.model and self.model.cache else {}}
