import sqlite3
import time
from dataclasses import dataclass

from database.jsonutil import ArchiveError, Object, identifier, integer, obj, objects
from database.store import Store

from .client import Client


@dataclass(frozen=True)
class SyncOptions:
    page_size: int = 100
    max_pages: int = 20
    delay: float = 0.3
    resume: bool = False
    incremental: bool = False


def message_order(message: Object) -> tuple[int, int]:
    return integer(message.get("time"), "消息时间"), integer(message.get("real_seq", "0"), "消息序号")


def history_params(kind: str, peer: str, cursor: str, count: int) -> Object:
    return {"group_id" if kind == "group" else "user_id": peer,
            "message_seq": cursor, "count": count, "reverse_order": cursor != "0",
            "reverseOrder": cursor != "0", "disable_get_url": True,
            "parse_mult_msg": False, "quick_reply": False}


def llbot_history_params(store: Store, kind: str, peer: str, cursor: str, count: int) -> Object | None:
    sequence = 0
    if cursor != '0':
        rows = store.db.execute('SELECT real_seq FROM messages WHERE kind=? AND peer_id=? AND message_id=? LIMIT 2',
                                (kind, peer, cursor)).fetchall()
        if len(rows) != 1 or not rows[0][0]:
            raise ArchiveError('LLBot 历史游标缺少对应的 QQ 消息序号')
        sequence = int(rows[0][0]) - 1
        if sequence <= 0:
            return None
    return {'group_id' if kind == 'group' else 'user_id': peer, 'message_seq': sequence,
            'count': count, 'reverseOrder': bool(sequence)}


def llbot_message(message: Object) -> Object:
    seq = message.get('message_seq')
    if type(seq) in {int, str} and str(seq).isascii() and str(seq).isdecimal():
        return {**message, 'real_seq': str(seq)}
    return message


class Syncer:
    def __init__(self, client: Client, store: Store):
        self.client, self.store = client, store

    def run(self, account: str, kind: str, peer: str, options: SyncOptions) -> Object:
        if not 2 <= options.page_size <= 500 or options.max_pages < 1 or options.delay < 0:
            raise ArchiveError("分页参数无效：page_size 需为 2–500，pages 至少 1，delay 不得为负")
        self.store.target(account, kind, peer)
        cursor = self.store.cursor(account, kind, peer) if options.resume else "0"
        run = self.store.start_run(account, kind, peer, cursor)
        try:
            status = self._pages(run, account, kind, peer, cursor, options)
        except (ArchiveError, OSError, ValueError, sqlite3.Error) as error:
            self.store.finish_run(run, "error", str(error))
            raise
        except BaseException as error:
            self.store.finish_run(run, "interrupted" if isinstance(error, KeyboardInterrupt) else "error",
                                  type(error).__name__)
            raise
        return self.store.finish_run(run, status)

    def _pages(self, run: int, account: str, kind: str, peer: str,
               cursor: str, options: SyncOptions) -> str:
        action = "get_group_msg_history" if kind == "group" else "get_friend_msg_history"
        visited = {cursor}
        previous_oldest: tuple[int, int] | None = None
        for page in range(options.max_pages):
            llbot = getattr(getattr(self.client, 'config', None), 'bridge', '') == 'llbot'
            params = (llbot_history_params(self.store, kind, peer, cursor, options.page_size) if llbot else
                      history_params(kind, peer, cursor, options.page_size))
            if params is None:
                return 'source_empty'
            data = obj(self.client.call(action, params))
            rows = objects(data.get("messages"), "历史消息列表")
            if llbot:
                rows = [llbot_message(row) for row in rows]
            if not rows:
                return "source_empty"
            oldest = min(rows, key=message_order)
            next_cursor = identifier(oldest.get("message_id"), "分页消息 ID")
            stalled = next_cursor in visited or (previous_oldest is not None and message_order(oldest) >= previous_oldest)
            inserted = self.store.save_page(run, account, kind, peer, rows, cursor if stalled else next_cursor)
            if stalled:
                return "source_stalled"
            if options.incremental and inserted == 0:
                return "overlap_found"
            visited.add(next_cursor)
            previous_oldest = message_order(oldest)
            cursor = next_cursor
            if page + 1 < options.max_pages:
                time.sleep(options.delay)
        return "page_limit"
