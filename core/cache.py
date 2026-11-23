"""进程内短期推理结果缓存，合并相同输入的并发请求。"""

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from threading import Lock

from database.jsonutil import Json


def cache_digest(value: Json) -> str:
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(serialized.encode()).hexdigest()


class CompletionCache:
    def __init__(self, *, ttl: float = 1800, limit: int = 512):
        if ttl <= 0 or limit <= 0:
            raise ValueError('缓存有效期和容量必须大于 0')
        self.ttl, self.limit = ttl, limit
        self._results: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._pending: dict[str, Future[str]] = {}
        self._lock = Lock()
        self._hits = self._misses = self._coalesced = self._failures = 0

    def get_or_load(self, key: str, loader: Callable[[], str]) -> str:
        with self._lock:
            self._prune()
            entry = self._results.get(key)
            if entry is not None:
                self._results.move_to_end(key)
                self._hits += 1
                return entry[1]
            future = self._pending.get(key)
            owner = future is None
            if future is None:
                self._misses += 1
                future = self._pending[key] = Future()
            else:
                self._coalesced += 1
        if not owner:
            return future.result()
        return self._load(key, future, loader)

    def _load(self, key: str, future: Future[str], loader: Callable[[], str]) -> str:
        try:
            result = loader()
        except BaseException as error:
            with self._lock:
                self._failures += 1
                future.set_exception(error)
                del self._pending[key]
            raise
        with self._lock:
            if len(result) <= 8192:
                self._results[key] = time.monotonic() + self.ttl, result
                if len(self._results) > self.limit:
                    self._results.popitem(last=False)
            future.set_result(result)
            del self._pending[key]
        return result

    def _prune(self) -> None:
        now = time.monotonic()
        for key in [key for key, (expires, _) in self._results.items() if expires <= now]:
            del self._results[key]

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._prune()
            return {'hits': self._hits, 'misses': self._misses,
                    'coalesced': self._coalesced, 'failures': self._failures,
                    'pending': len(self._pending), 'entries': len(self._results)}
