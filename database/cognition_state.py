"""串行认知管线的队列、话题、带来源记忆和可失效缓存。"""

import hashlib
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager

from .cognition_source import message_ref
from .jsonutil import ArchiveError, Json, Object, dumps, loads, obj, objects

PROFILE_ENTRIES_PER_USER = 6

SCHEMA = """
CREATE TABLE IF NOT EXISTS cognition_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cognition_streams (
    account_id TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('group','private')),
    peer_id TEXT NOT NULL, last_read_at INTEGER NOT NULL DEFAULT 0,
    last_checked_at INTEGER NOT NULL DEFAULT 0, last_checked_count INTEGER NOT NULL DEFAULT 0,
    retry_at INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '', last_failed_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(account_id,kind,peer_id)
);
CREATE TABLE IF NOT EXISTS cognition_pending (
    account_id TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('group','private')),
    peer_id TEXT NOT NULL, message_id TEXT NOT NULL, row_id INTEGER NOT NULL,
    sender_id TEXT NOT NULL, mentioned INTEGER NOT NULL CHECK(mentioned IN (0,1)),
    received_at INTEGER NOT NULL, status TEXT NOT NULL CHECK(status IN ('pending','processed')),
    revoked INTEGER NOT NULL DEFAULT 0 CHECK(revoked IN (0,1)),
    PRIMARY KEY(account_id,kind,peer_id,message_id), UNIQUE(account_id,kind,peer_id,row_id)
);
CREATE INDEX IF NOT EXISTS cognition_pending_queue
    ON cognition_pending(status,account_id,kind,peer_id,row_id);
CREATE TABLE IF NOT EXISTS cognition_revoked (
    account_id TEXT NOT NULL, kind TEXT NOT NULL, peer_id TEXT NOT NULL, message_id TEXT NOT NULL,
    PRIMARY KEY(account_id,kind,peer_id,message_id)
);
CREATE TABLE IF NOT EXISTS cognition_checks (
    id INTEGER PRIMARY KEY, account_id TEXT NOT NULL, kind TEXT NOT NULL, peer_id TEXT NOT NULL,
    checked_at INTEGER NOT NULL, pending_count INTEGER NOT NULL,
    did_read INTEGER NOT NULL CHECK(did_read IN (0,1)), reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS cognition_checks_stream
    ON cognition_checks(account_id,kind,peer_id,id DESC);
CREATE TABLE IF NOT EXISTS cognition_batches (
    batch_id TEXT PRIMARY KEY, account_id TEXT NOT NULL, kind TEXT NOT NULL, peer_id TEXT NOT NULL,
    row_ids_json TEXT NOT NULL, topic_json TEXT, selection_json TEXT, memory_json TEXT,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','finished'))
);
CREATE TABLE IF NOT EXISTS cognition_topics (
    account_id TEXT NOT NULL, kind TEXT NOT NULL, peer_id TEXT NOT NULL, topic_id TEXT NOT NULL,
    name TEXT NOT NULL, summary TEXT NOT NULL, updated_at INTEGER NOT NULL,
    PRIMARY KEY(account_id,kind,peer_id,topic_id)
);
CREATE TABLE IF NOT EXISTS cognition_topic_messages (
    account_id TEXT NOT NULL, kind TEXT NOT NULL, peer_id TEXT NOT NULL, topic_id TEXT NOT NULL,
    message_id TEXT NOT NULL, row_id INTEGER NOT NULL, sender_id TEXT NOT NULL,
    source_ref TEXT NOT NULL, score INTEGER NOT NULL CHECK(score BETWEEN 0 AND 100),
    rationale TEXT NOT NULL, updated_at INTEGER NOT NULL,
    PRIMARY KEY(account_id,kind,peer_id,topic_id,message_id),
    FOREIGN KEY(account_id,kind,peer_id,topic_id)
        REFERENCES cognition_topics(account_id,kind,peer_id,topic_id)
);
CREATE TABLE IF NOT EXISTS cognition_memories (
    memory_id TEXT PRIMARY KEY, account_id TEXT NOT NULL, kind TEXT NOT NULL, peer_id TEXT NOT NULL,
    topic_id TEXT NOT NULL, entry_key TEXT NOT NULL,
    category TEXT NOT NULL CHECK(category IN ('profile','personality','memory')),
    user_id TEXT NOT NULL, content TEXT NOT NULL, importance INTEGER NOT NULL, confidence INTEGER NOT NULL,
    evidence_json TEXT NOT NULL, snapshot_json TEXT NOT NULL,
    version INTEGER NOT NULL, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
    active INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0,1)),
    FOREIGN KEY(account_id,kind,peer_id,topic_id)
        REFERENCES cognition_topics(account_id,kind,peer_id,topic_id)
);
CREATE INDEX IF NOT EXISTS cognition_memories_recall
    ON cognition_memories(account_id,category,user_id,importance DESC,updated_at DESC);
CREATE INDEX IF NOT EXISTS cognition_memories_by_topic
    ON cognition_memories(account_id,kind,peer_id,topic_id,importance DESC);
CREATE TABLE IF NOT EXISTS cognition_topic_controls (
    account_id TEXT NOT NULL, kind TEXT NOT NULL, peer_id TEXT NOT NULL, topic_id TEXT NOT NULL,
    name TEXT, hidden INTEGER NOT NULL DEFAULT 0 CHECK(hidden IN (0,1)),
    PRIMARY KEY(account_id,kind,peer_id,topic_id)
);
CREATE TABLE IF NOT EXISTS cognition_excluded_sources (
    account_id TEXT NOT NULL, kind TEXT NOT NULL, peer_id TEXT NOT NULL, topic_id TEXT NOT NULL,
    message_id TEXT NOT NULL, PRIMARY KEY(account_id,kind,peer_id,topic_id,message_id)
);
CREATE INDEX IF NOT EXISTS cognition_topic_by_message
    ON cognition_topic_messages(account_id,kind,peer_id,message_id,topic_id);
CREATE VIEW IF NOT EXISTS cognition_cards AS
    SELECT t.account_id,t.kind,t.peer_id,t.topic_id,COALESCE(c.name,t.name) name,t.summary,
           t.updated_at,COALESCE(c.hidden,0) hidden FROM cognition_topics t
    LEFT JOIN cognition_topic_controls c USING(account_id,kind,peer_id,topic_id);
CREATE TABLE IF NOT EXISTS cognition_hidden_memories (
    memory_id TEXT PRIMARY KEY REFERENCES cognition_memories(memory_id)
);
CREATE VIEW IF NOT EXISTS cognition_visible_memories AS
    SELECT m.* FROM cognition_memories m JOIN cognition_cards c USING(account_id,kind,peer_id,topic_id)
    WHERE m.active=1 AND c.hidden=0 AND NOT EXISTS
        (SELECT 1 FROM cognition_hidden_memories h WHERE h.memory_id=m.memory_id);
CREATE TABLE IF NOT EXISTS cognition_memory_versions (
    memory_id TEXT NOT NULL REFERENCES cognition_memories(memory_id), version INTEGER NOT NULL,
    snapshot_json TEXT NOT NULL, evidence_json TEXT NOT NULL, created_at INTEGER NOT NULL,
    PRIMARY KEY(memory_id,version)
);
CREATE TABLE IF NOT EXISTS cognition_cache (
    cache_key TEXT PRIMARY KEY, account_id TEXT NOT NULL, cache_version INTEGER NOT NULL,
    result_json TEXT NOT NULL
);
"""


def _text(item: Object, key: str, *, empty: bool = False) -> str:
    value = item.get(key)
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ArchiveError(f"认知数据 {key} 必须是{'字符串' if empty else '非空字符串'}")
    return value


def _number(item: Object, key: str, *, maximum: int | None = None) -> int:
    value = item.get(key)
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ArchiveError(f"认知数据 {key} 的数值范围无效")
    return value


def _scope(account_id: str, kind: str, peer_id: str) -> tuple[str, str, str]:
    if not account_id or not peer_id or kind not in {'group', 'private'}:
        raise ArchiveError("认知会话范围无效")
    return account_id, kind, peer_id


def _row_ids(values: list[int]) -> list[int]:
    if not values or any(type(value) is not int or value <= 0 for value in values):
        raise ArchiveError("认知批次必须包含有效的归档行 ID")
    return sorted(set(values))


def _hash(value: Json) -> str:
    return hashlib.sha256(dumps(value).encode('utf-8')).hexdigest()


def _error_type(error: str) -> str:
    match = re.match(r'^\s*([A-Za-z_][A-Za-z0-9_.]{0,79}(?:Error|Exception|Timeout|Failure))\s*(?::|$)', error)
    return match[1] if match else 'CognitionProcessingError'


def _source_ref(scope: tuple[str, str, str], item: Object) -> str:
    reference = _text(item, 'source_ref')
    if reference != message_ref(*scope, _text(item, 'message_id')):
        raise ArchiveError('消息来源引用与完整会话范围不匹配')
    return reference


class CognitionState:
    """复用调用方连接；所有写入使用保存点，兼容调用方已有事务。"""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        with self._transaction():
            for statement in SCHEMA.split(';'):
                if statement.strip():
                    self.db.execute(statement)
            self.db.execute("INSERT OR IGNORE INTO cognition_meta VALUES ('schema','1')")
            self.db.execute("INSERT OR IGNORE INTO cognition_meta VALUES ('cache_version','0')")
            if self.get_meta('schema') != '1':
                raise ArchiveError("认知数据库版本不受支持")

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self.db.execute('SAVEPOINT cognition_write')
        try:
            yield
            self.db.execute('RELEASE SAVEPOINT cognition_write')
        except BaseException:
            self.db.execute('ROLLBACK TO SAVEPOINT cognition_write')
            self.db.execute('RELEASE SAVEPOINT cognition_write')
            raise

    def get_meta(self, key: str) -> str | None:
        row = self.db.execute('SELECT value FROM cognition_meta WHERE key=?', (key,)).fetchone()
        return str(row['value']) if row is not None else None

    def set_meta(self, key: str, value: str) -> None:
        if key in {'schema', 'cache_version'}:
            raise ArchiveError("不能覆盖认知数据库内部状态")
        with self._transaction():
            self.db.execute("""INSERT INTO cognition_meta VALUES (?,?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value""", (key, value))

    def _ensure_stream(self, scope: tuple[str, str, str]) -> None:
        self.db.execute("""INSERT OR IGNORE INTO cognition_streams(account_id,kind,peer_id)
            VALUES (?,?,?)""", scope)

    def observe(self, account_id: str, kind: str, peer_id: str, message_id: str,
                row_id: int, sender_id: str, mentioned: bool, received_at: int | None = None) -> bool:
        scope = _scope(account_id, kind, peer_id)
        if not message_id or not sender_id or type(row_id) is not int or row_id <= 0:
            raise ArchiveError("待处理消息引用无效")
        received = int(time.time()) if received_at is None else received_at
        if type(received) is not int or received < 0 or type(mentioned) is not bool:
            raise ArchiveError("待处理消息时间或提及标记无效")
        with self._transaction():
            self._ensure_stream(scope)
            revoked = self.db.execute("""SELECT 1 FROM cognition_revoked
                WHERE account_id=? AND kind=? AND peer_id=? AND message_id=?""", (*scope, message_id)).fetchone()
            inserted = self.db.execute("""INSERT INTO cognition_pending
                (account_id,kind,peer_id,message_id,row_id,sender_id,mentioned,received_at,status,revoked)
                VALUES (?,?,?,?,?,?,?,?,'pending',?)
                ON CONFLICT(account_id,kind,peer_id,message_id) DO NOTHING""",
                (*scope, message_id, row_id, sender_id, int(mentioned), received, int(revoked is not None))).rowcount
        return inserted == 1

    def observe_context(self, account_id: str, kind: str, peer_id: str, message_id: str,
                        row_id: int, sender_id: str, received_at: int) -> None:
        scope = _scope(account_id, kind, peer_id)
        if not message_id or not sender_id or type(row_id) is not int or row_id <= 0:
            raise ArchiveError('上下文消息引用无效')
        if type(received_at) is not int or received_at < 0:
            raise ArchiveError('上下文消息时间无效')
        with self._transaction():
            revoked = self.db.execute("""SELECT 1 FROM cognition_revoked
                WHERE account_id=? AND kind=? AND peer_id=? AND message_id=?""", (*scope, message_id)).fetchone()
            self.db.execute("""INSERT INTO cognition_pending
                (account_id,kind,peer_id,message_id,row_id,sender_id,mentioned,received_at,status,revoked)
                VALUES (?,?,?,?,?,?,0,?,'processed',?)
                ON CONFLICT(account_id,kind,peer_id,message_id) DO NOTHING""",
                (*scope, message_id, row_id, sender_id, received_at, int(revoked is not None)))

    def streams(self, now: int, limit: int = 100, *, default_groups: frozenset[str] | None = None,
                learning_access: dict[str, frozenset[str]] | None = None) -> list[Object]:
        self._limit(limit)
        allowed = ''
        args: list[str | int] = []
        if default_groups is not None:
            clauses, args = ["kind='private'"], list(sorted(default_groups))
            if default_groups:
                clauses.append(f"peer_id IN ({','.join('?' for _ in default_groups)})")
            for account, groups in (learning_access or {}).items():
                if groups:
                    clauses.append(f"(account_id=? AND peer_id IN ({','.join('?' for _ in groups)}))")
                    args.extend((account, *sorted(groups)))
            allowed = ' AND (' + ' OR '.join(clauses) + ')'
        rows = self.db.execute(f"""SELECT s.*,p.pending_count,p.oldest_at,p.last_at,p.mentioned
            FROM cognition_streams s JOIN (
                SELECT account_id,kind,peer_id,COUNT(*) pending_count,MIN(received_at) oldest_at,
                    MAX(received_at) last_at,MAX(mentioned) mentioned
                FROM cognition_pending WHERE status='pending'{allowed} GROUP BY account_id,kind,peer_id
            ) p USING(account_id,kind,peer_id) WHERE s.retry_at<=?
            ORDER BY s.last_checked_at,p.oldest_at,s.account_id,s.kind,s.peer_id LIMIT ?""",
            (*args, now, limit)).fetchall()
        return [self._stream(row) for row in rows]

    def _stream(self, row: sqlite3.Row) -> Object:
        scope = str(row['account_id']), str(row['kind']), str(row['peer_id'])
        checks = self.db.execute("""SELECT checked_at,pending_count,did_read,reason FROM cognition_checks
            WHERE account_id=? AND kind=? AND peer_id=? ORDER BY id DESC LIMIT 3""", scope).fetchall()
        result: Object = {key: str(row[key]) for key in ('account_id', 'kind', 'peer_id')}
        for key in ('pending_count', 'oldest_at', 'last_at', 'last_read_at', 'last_checked_at',
                    'last_checked_count', 'retry_at', 'failures'):
            result[key] = int(row[key])
        result['mentioned'] = bool(row['mentioned'])
        result['recent_checks'] = [
            {'at': int(check['checked_at']), 'pending_count': int(check['pending_count']),
             'read': bool(check['did_read']), 'reason': str(check['reason'])} for check in checks]
        return result

    def pending(self, account_id: str, kind: str, peer_id: str, limit: int = 32) -> list[Object]:
        self._limit(limit)
        rows = self.db.execute("""SELECT row_id,message_id,sender_id,mentioned,received_at FROM cognition_pending
            WHERE account_id=? AND kind=? AND peer_id=? AND status='pending' ORDER BY row_id LIMIT ?""",
            (*_scope(account_id, kind, peer_id), limit)).fetchall()
        return [{'row_id': int(row['row_id']), 'message_id': str(row['message_id']),
                 'sender_id': str(row['sender_id']), 'mentioned': bool(row['mentioned']),
                 'received_at': int(row['received_at'])} for row in rows]

    def is_pending(self, account_id: str, kind: str, peer_id: str, message_id: str) -> bool:
        row = self.db.execute("""SELECT 1 FROM cognition_pending
            WHERE account_id=? AND kind=? AND peer_id=? AND message_id=? AND status='pending'""",
            (*_scope(account_id, kind, peer_id), message_id)).fetchone()
        return row is not None

    def record_check(self, account_id: str, kind: str, peer_id: str, pending_count: int,
                     read: bool, reason: str, now: int) -> None:
        scope = _scope(account_id, kind, peer_id)
        if type(pending_count) is not int or pending_count < 0 or type(read) is not bool:
            raise ArchiveError("认知查看检查数据无效")
        with self._transaction():
            self._ensure_stream(scope)
            self.db.execute("""INSERT INTO cognition_checks
                (account_id,kind,peer_id,checked_at,pending_count,did_read,reason) VALUES (?,?,?,?,?,?,?)""",
                (*scope, now, pending_count, int(read), reason[:500]))
            self.db.execute("""UPDATE cognition_streams SET last_checked_at=?,last_checked_count=?,
                last_read_at=CASE WHEN ? THEN ? ELSE last_read_at END
                WHERE account_id=? AND kind=? AND peer_id=?""", (now, pending_count, int(read), now, *scope))
            self.db.execute("""DELETE FROM cognition_checks WHERE account_id=? AND kind=? AND peer_id=?
                AND id NOT IN (SELECT id FROM cognition_checks WHERE account_id=? AND kind=? AND peer_id=?
                ORDER BY id DESC LIMIT 3)""", (*scope, *scope))

    def batch(self, account_id: str, kind: str, peer_id: str, row_ids: list[int]) -> Object:
        scope, rows = _scope(account_id, kind, peer_id), _row_ids(row_ids)
        batch_id = _hash([*scope, rows])
        with self._transaction():
            existing = self.db.execute('SELECT * FROM cognition_batches WHERE batch_id=?', (batch_id,)).fetchone()
            if existing is None:
                self._check_pending(scope, rows)
                self.db.execute("""INSERT INTO cognition_batches
                    (batch_id,account_id,kind,peer_id,row_ids_json) VALUES (?,?,?,?,?)""",
                    (batch_id, *scope, dumps(rows)))
                existing = self.db.execute('SELECT * FROM cognition_batches WHERE batch_id=?', (batch_id,)).fetchone()
        if existing is None:
            raise ArchiveError("认知批次创建失败")
        return {'batch_id': batch_id, **{f'{stage}_result': self._stage_value(existing[f'{stage}_json'])
                                      for stage in ('topic', 'selection', 'memory')}}

    @staticmethod
    def _stage_value(value: str | None) -> Object | None:
        return obj(loads(value), '认知阶段结果') if value is not None else None

    def save_stage(self, batch_id: str, stage: str, result: Object) -> None:
        if stage not in {'topic', 'selection', 'memory'}:
            raise ArchiveError("认知阶段类型无效")
        with self._transaction():
            changed = self.db.execute(
                f"UPDATE cognition_batches SET {stage}_json=? WHERE batch_id=? AND status='pending'",
                (dumps(result), batch_id)).rowcount
            if changed != 1:
                raise ArchiveError("认知批次不存在或已完成")

    def reset_batch(self, batch_id: str) -> None:
        with self._transaction():
            self.db.execute("""UPDATE cognition_batches SET topic_json=NULL,selection_json=NULL,memory_json=NULL
                WHERE batch_id=? AND status='pending'""", (batch_id,))

    def fail(self, account_id: str, kind: str, peer_id: str, error: str, now: int) -> None:
        scope = _scope(account_id, kind, peer_id)
        with self._transaction():
            self._ensure_stream(scope)
            row = self.db.execute("""SELECT failures FROM cognition_streams
                WHERE account_id=? AND kind=? AND peer_id=?""", scope).fetchone()
            failures = int(row['failures']) + 1 if row is not None else 1
            delay = min(300, 5 * 2 ** min(failures - 1, 6))
            self.db.execute("""UPDATE cognition_streams SET failures=?,retry_at=?,last_error=?,last_failed_at=?
                WHERE account_id=? AND kind=? AND peer_id=?""",
                (failures, now + delay, _error_type(error), now, *scope))

    def topics(self, account_id: str, kind: str, peer_id: str, limit: int = 20) -> list[Object]:
        self._limit(limit)
        rows = self.db.execute("""SELECT topic_id,name,summary FROM cognition_cards
            WHERE account_id=? AND kind=? AND peer_id=? AND hidden=0 ORDER BY updated_at DESC,topic_id LIMIT ?""",
            (*_scope(account_id, kind, peer_id), limit)).fetchall()
        return [{key: str(row[key]) for key in ('topic_id', 'name', 'summary')} for row in rows]

    def finish(self, batch_id: str, account_id: str, kind: str, peer_id: str, row_ids: list[int],
               topics: list[Object], selections: list[Object], memories: list[Object], now: int) -> None:
        scope, rows = _scope(account_id, kind, peer_id), _row_ids(row_ids)
        with self._transaction():
            batch = self.db.execute('SELECT * FROM cognition_batches WHERE batch_id=?', (batch_id,)).fetchone()
            if batch is None or batch_id != _hash([*scope, rows]):
                raise ArchiveError("认知批次范围不匹配")
            if batch['status'] == 'finished':
                return
            self._check_pending(scope, rows)
            for topic in topics:
                self._save_topic(scope, topic, now)
            for selection in selections:
                self._save_selection(scope, rows, selection, now)
            for memory in memories:
                self._save_memory(scope, memory, now)
            self._ack(batch_id, scope, rows, now)

    def _check_pending(self, scope: tuple[str, str, str], rows: list[int]) -> None:
        placeholders = ','.join('?' for _ in rows)
        count = self.db.execute(f"""SELECT COUNT(*) FROM cognition_pending
            WHERE account_id=? AND kind=? AND peer_id=? AND status='pending'
            AND row_id IN ({placeholders})""", (*scope, *rows)).fetchone()[0]
        if count != len(rows):
            raise ArchiveError("认知批次包含会话外消息或已处理消息")

    def _save_topic(self, scope: tuple[str, str, str], topic: Object, now: int) -> None:
        key = (*scope, _text(topic, 'topic_id'))
        if self.db.execute("""SELECT 1 FROM cognition_excluded_sources
            WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=? LIMIT 1""", key).fetchone():
            self.db.execute("""UPDATE cognition_topics SET updated_at=?
                WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=?""", (now, *key))
            return
        self.db.execute("""INSERT INTO cognition_topics VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(account_id,kind,peer_id,topic_id) DO UPDATE SET
            name=excluded.name,summary=excluded.summary,updated_at=excluded.updated_at""",
            (*key, _text(topic, 'name'), _text(topic, 'summary', empty=True), now))

    def _require_topic(self, scope: tuple[str, str, str], topic_id: str) -> None:
        exists = self.db.execute("""SELECT 1 FROM cognition_topics
            WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=?""", (*scope, topic_id)).fetchone()
        if exists is None:
            raise ArchiveError("记忆或消息引用的话题不在当前会话")

    def _save_selection(self, scope: tuple[str, str, str], rows: list[int], item: Object, now: int) -> None:
        topic_id, row_id = _text(item, 'topic_id'), _number(item, 'row_id')
        self._require_topic(scope, topic_id)
        message_id, sender_id = _text(item, 'message_id'), _text(item, 'sender_id')
        if self._excluded(scope, topic_id, message_id):
            return
        source = self.db.execute("""SELECT message_id,sender_id,status FROM cognition_pending
            WHERE account_id=? AND kind=? AND peer_id=? AND row_id=? AND revoked=0""", (*scope, row_id)).fetchone()
        if source is None or (source['message_id'], source['sender_id']) != (message_id, sender_id):
            raise ArchiveError('话题消息必须引用当前来源会话的实际消息')
        if row_id not in rows and source['status'] != 'processed':
            raise ArchiveError('话题消息不能越过其他未完成批次读取待处理原文')
        self.db.execute("""INSERT INTO cognition_topic_messages VALUES (?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(account_id,kind,peer_id,topic_id,message_id) DO UPDATE SET
            score=excluded.score,rationale=excluded.rationale,source_ref=excluded.source_ref,updated_at=excluded.updated_at""",
            (*scope, topic_id, message_id, row_id, sender_id, _source_ref(scope, item),
             _number(item, 'score', maximum=100), _text(item, 'rationale', empty=True), now))

    def _memory_snapshot(self, scope: tuple[str, str, str], item: Object) -> Object:
        topic_id, category = _text(item, 'topic_id'), _text(item, 'category')
        self._require_topic(scope, topic_id)
        user_id = item.get('user_id')
        if user_id is not None and not isinstance(user_id, str):
            raise ArchiveError("记忆参与者 ID 无效")
        if category not in {'profile', 'personality', 'memory'} or (category != 'memory' and not user_id):
            raise ArchiveError("画像、性格或记忆类别无效")
        if user_id and not user_id.strip():
            raise ArchiveError('记忆参与者 ID 无效')
        evidence = self._evidence(scope, topic_id, objects(item.get('evidence'), '记忆证据'))
        if user_id and any(entry['sender_id'] != user_id for entry in evidence):
            raise ArchiveError('参与者画像和记忆必须依据该用户本人消息')
        return {'source_scope': {'account_id': scope[0], 'kind': scope[1], 'peer_id': scope[2]},
                'topic_id': topic_id, 'entry_key': _text(item, 'entry_key'), 'category': category,
                'user_id': user_id or '', 'content': _text(item, 'content'),
                'importance': _number(item, 'importance', maximum=100),
                'confidence': _number(item, 'confidence', maximum=100), 'evidence': evidence}

    def _evidence(self, scope: tuple[str, str, str], topic_id: str, items: list[Object]) -> list[Object]:
        if not items:
            raise ArchiveError("记忆结论必须保留实际消息证据")
        result: dict[str, Object] = {}
        for item in items:
            row_id, message_id = _number(item, 'row_id'), _text(item, 'message_id')
            sender_id = _text(item, 'sender_id')
            source = self.db.execute("""SELECT p.message_id,p.sender_id FROM cognition_pending p
                JOIN cognition_topic_messages t USING(account_id,kind,peer_id,message_id,row_id,sender_id)
                WHERE p.account_id=? AND p.kind=? AND p.peer_id=? AND p.row_id=? AND p.revoked=0
                AND t.topic_id=?""", (*scope, row_id, topic_id)).fetchone()
            if source is None or (source['message_id'], source['sender_id']) != (message_id, sender_id):
                raise ArchiveError('记忆证据必须引用对应话题已选择的实际消息')
            evidence: Object = {'source_ref': _source_ref(scope, item), 'message_id': message_id,
                                'row_id': row_id, 'sender_id': sender_id}
            result[dumps(evidence)] = evidence
        return [result[key] for key in sorted(result)]

    def _excluded(self, scope: tuple[str, str, str], topic_id: str, message_id: str) -> bool:
        return self.db.execute("""SELECT 1 FROM cognition_excluded_sources
            WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=? AND message_id=?""",
            (*scope, topic_id, message_id)).fetchone() is not None

    def _save_memory(self, scope: tuple[str, str, str], item: Object, now: int) -> None:
        topic_id = _text(item, 'topic_id')
        if any(self._excluded(scope, topic_id, _text(value, 'message_id'))
               for value in objects(item.get('evidence'), '记忆证据')):
            return
        snapshot = self._memory_snapshot(scope, item)
        memory_id = _hash([*scope, snapshot['topic_id'], snapshot['category'], snapshot['user_id'], snapshot['entry_key']])
        encoded, evidence = dumps(snapshot), dumps(snapshot['evidence'])
        old = self.db.execute('SELECT version,snapshot_json FROM cognition_memories WHERE memory_id=?', (memory_id,)).fetchone()
        if old is not None and old['snapshot_json'] == encoded:
            return
        version = int(old['version']) + 1 if old is not None else 1
        self.db.execute("""INSERT INTO cognition_memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)
            ON CONFLICT(memory_id) DO UPDATE SET content=excluded.content,importance=excluded.importance,
            confidence=excluded.confidence,evidence_json=excluded.evidence_json,snapshot_json=excluded.snapshot_json,
            version=excluded.version,updated_at=excluded.updated_at,active=1""",
            (memory_id, *scope, snapshot['topic_id'], snapshot['entry_key'], snapshot['category'],
             snapshot['user_id'], snapshot['content'], snapshot['importance'], snapshot['confidence'],
             evidence, encoded, version, now, now))
        self.db.execute('INSERT INTO cognition_memory_versions VALUES (?,?,?,?,?)',
                        (memory_id, version, encoded, evidence, now))

    def _ack(self, batch_id: str, scope: tuple[str, str, str], rows: list[int], now: int) -> None:
        placeholders = ','.join('?' for _ in rows)
        self.db.execute(f"""UPDATE cognition_pending SET status='processed'
            WHERE account_id=? AND kind=? AND peer_id=? AND row_id IN ({placeholders})""", (*scope, *rows))
        self.db.execute("UPDATE cognition_batches SET status='finished' WHERE batch_id=?", (batch_id,))
        self.db.execute("""UPDATE cognition_streams SET last_read_at=?,failures=0,retry_at=0,last_error=''
            WHERE account_id=? AND kind=? AND peer_id=?""", (now, *scope))
        self._invalidate_cache()

    def _invalidate_cache(self) -> None:
        self.db.execute("UPDATE cognition_meta SET value=CAST(value AS INTEGER)+1 WHERE key='cache_version'")
        self.db.execute('DELETE FROM cognition_cache')

    def revoke(self, account_id: str, kind: str, peer_id: str, message_id: str) -> None:
        scope = _scope(account_id, kind, peer_id)
        with self._transaction():
            first = self.db.execute('INSERT OR IGNORE INTO cognition_revoked VALUES (?,?,?,?)', (*scope, message_id)).rowcount == 1
            selected = self.db.execute("""SELECT 1 FROM cognition_topic_messages
                WHERE account_id=? AND kind=? AND peer_id=? AND message_id=? LIMIT 1""", (*scope, message_id)).fetchone()
            dependencies = self._dependent_memories(scope, message_id)
            if not first and selected is None and not dependencies:
                return
            self.db.execute("""UPDATE cognition_pending SET revoked=1
                WHERE account_id=? AND kind=? AND peer_id=? AND message_id=?""", (*scope, message_id))
            self._withdraw_topics(scope, message_id)
            for row in dependencies:
                self.db.execute('UPDATE cognition_memories SET active=0 WHERE memory_id=?', (row['memory_id'],))
                self.db.execute("""UPDATE cognition_topics SET summary='',name='待重新归纳的话题'
                    WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=
                    (SELECT topic_id FROM cognition_memories WHERE memory_id=?)""", (*scope, row['memory_id']))
            self._reset_stages(scope)
            self._invalidate_cache()

    def _dependent_memories(self, scope: tuple[str, str, str], message_id: str) -> list[sqlite3.Row]:
        rows = self.db.execute("""SELECT memory_id,evidence_json FROM cognition_memories
            WHERE account_id=? AND kind=? AND peer_id=? AND active=1""", scope).fetchall()
        return [row for row in rows if any(item.get('message_id') == message_id
                for item in objects(loads(row['evidence_json']), '记忆证据'))]

    def _withdraw_topics(self, scope: tuple[str, str, str], message_id: str) -> None:
        self.db.execute("""UPDATE cognition_topics SET summary='',name='待重新归纳的话题'
            WHERE account_id=? AND kind=? AND peer_id=? AND topic_id IN
            (SELECT topic_id FROM cognition_topic_messages
             WHERE account_id=? AND kind=? AND peer_id=? AND message_id=?)""", (*scope, *scope, message_id))
        self.db.execute("""DELETE FROM cognition_topic_messages
            WHERE account_id=? AND kind=? AND peer_id=? AND message_id=?""", (*scope, message_id))

    def _reset_stages(self, scope: tuple[str, str, str]) -> None:
        self.db.execute("""UPDATE cognition_batches SET topic_json=NULL,selection_json=NULL,memory_json=NULL
            WHERE account_id=? AND kind=? AND peer_id=? AND status='pending'""", scope)

    def selected_refs(self, account_id: str, user_ids: list[str], kind: str,
                      peer_id: str, limit: int = 20, *, group_ids: frozenset[str] | None = None) -> list[Object]:
        scope = _scope(account_id, kind, peer_id)
        self._limit(limit)
        if any(not isinstance(user_id, str) or not user_id for user_id in user_ids):
            raise ArchiveError('有用消息检索参与者 ID 无效')
        if kind == 'group' and group_ids is not None and peer_id not in group_ids:
            return []
        users = sorted(set(user_ids))
        user_clause = (f" OR (t.kind='group' AND t.sender_id IN ({','.join('?' for _ in users)}))"
                       if users and kind == 'group' else '')
        source_clause, sources = self._group_sources(kind, group_ids, 't.')
        rows = self.db.execute(f"""SELECT t.kind,t.peer_id,t.message_id,t.source_ref,
            MAX(t.score) score,MAX(t.updated_at) updated_at FROM cognition_topic_messages t
            JOIN cognition_pending p USING(account_id,kind,peer_id,message_id,row_id,sender_id)
            JOIN cognition_cards c USING(account_id,kind,peer_id,topic_id)
            WHERE t.account_id=? AND p.revoked=0 AND c.hidden=0 AND t.kind=? AND (t.peer_id=?{user_clause}){source_clause}
            GROUP BY t.account_id,t.kind,t.peer_id,t.message_id,t.source_ref
            ORDER BY score DESC,updated_at DESC,t.kind,t.peer_id,t.message_id LIMIT ?""",
            (*scope, *(users if kind == 'group' else []), *sources, limit)).fetchall()
        return [{'kind': str(row['kind']), 'peer_id': str(row['peer_id']),
                 'message_id': str(row['message_id']), 'source_ref': str(row['source_ref']),
                 'score': int(row['score'])} for row in rows]

    def recall(self, account_id: str, user_ids: list[str], kind: str, peer_id: str, limit: int = 20,
               *, group_ids: frozenset[str] | None = None) -> Object:
        scope = _scope(account_id, kind, peer_id)
        self._limit(limit)
        if any(not isinstance(user_id, str) or not user_id for user_id in user_ids):
            raise ArchiveError("记忆检索参与者 ID 无效")
        permitted = kind != 'group' or group_ids is None or peer_id in group_ids
        if not permitted:
            return {'cache_version': self._cache_version(), 'topics': [],
                    'participant_profiles': [], 'memory_entries': []}
        users, version = sorted(set(user_ids)), self._cache_version()
        source_clause, sources = self._group_sources(kind, group_ids)
        cache_key = _hash([*scope, users, limit, source_clause, sources])
        cached = self.db.execute('SELECT result_json FROM cognition_cache WHERE cache_key=? AND cache_version=?',
                                 (cache_key, version)).fetchone()
        if cached is not None:
            return obj(loads(cached['result_json']), '认知缓存')
        result: Object = {'cache_version': version, 'topics': self.topics(*scope),
                          'participant_profiles': self._profiles(scope, users, source_clause, sources),
                          'memory_entries': self._memories(scope, users, limit, source_clause, sources)}
        with self._transaction():
            self.db.execute("""INSERT INTO cognition_cache VALUES (?,?,?,?) ON CONFLICT(cache_key) DO UPDATE SET
                cache_version=excluded.cache_version,result_json=excluded.result_json""",
                (cache_key, account_id, version, dumps(result)))
        return result

    @staticmethod
    def _group_sources(kind: str, group_ids: frozenset[str] | None, prefix: str = '') -> tuple[str, list[str]]:
        if kind != 'group' or group_ids is None:
            return '', []
        if not group_ids:
            return ' AND 0', []
        return f" AND {prefix}peer_id IN ({','.join('?' for _ in group_ids)})", sorted(group_ids)

    def _profiles(self, scope: tuple[str, str, str], users: list[str], source_clause: str,
                  sources: list[str]) -> list[Object]:
        if not users:
            return []
        placeholders = ','.join('?' for _ in users)
        source_scope = "kind='group'" if scope[1] == 'group' else 'kind=? AND peer_id=?'
        parameters: tuple[str | int, ...] = (scope[0], *sources, *users, PROFILE_ENTRIES_PER_USER)
        if scope[1] == 'private':
            parameters = (scope[0], scope[1], scope[2], *users, PROFILE_ENTRIES_PER_USER)
        rows = self.db.execute(f"""SELECT * FROM (SELECT *,ROW_NUMBER() OVER
            (PARTITION BY user_id ORDER BY importance DESC,updated_at DESC,memory_id) profile_rank
            FROM cognition_visible_memories WHERE account_id=? AND category IN ('profile','personality')
            AND {source_scope}{source_clause}
            AND user_id IN ({placeholders})) WHERE profile_rank<=?
            ORDER BY user_id,importance DESC,updated_at DESC,memory_id""",
            parameters).fetchall()
        return [self._memory_value(row) for row in rows]

    def _memories(self, scope: tuple[str, str, str], users: list[str], limit: int, source_clause: str,
                  sources: list[str]) -> list[Object]:
        if scope[1] == 'group':
            user_clause = f" OR user_id IN ({','.join('?' for _ in users)})" if users else ''
            condition = f"kind='group' AND (peer_id=? OR user_id=''{user_clause})"
            parameters: tuple[str | int, ...] = (scope[0], scope[2], *users, *sources, limit)
        else:
            condition = 'kind=? AND peer_id=?'
            parameters = (*scope, limit)
        rows = self.db.execute(f"""SELECT * FROM cognition_visible_memories WHERE account_id=?
            AND category='memory' AND {condition}{source_clause}
            ORDER BY importance DESC,confidence DESC,updated_at DESC,memory_id LIMIT ?""",
            parameters).fetchall()
        return [self._memory_value(row) for row in rows]

    @staticmethod
    def _memory_value(row: sqlite3.Row) -> Object:
        return {**obj(loads(str(row['snapshot_json'])), '记忆结论'), 'memory_id': str(row['memory_id']),
                'version': int(row['version']), 'created_at': int(row['created_at']), 'updated_at': int(row['updated_at'])}

    def _cache_version(self) -> int:
        return int(self.get_meta('cache_version') or '0')

    @staticmethod
    def _limit(limit: int) -> None:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ArchiveError("认知读取条数须在 1–1000 内")

    def metrics(self) -> Object:
        row = self.db.execute("""SELECT (SELECT COUNT(*) FROM cognition_pending WHERE status='pending') messages,
            COUNT(*) conversations FROM (SELECT account_id,kind,peer_id FROM cognition_pending
            WHERE status='pending' GROUP BY account_id,kind,peer_id)""").fetchone()
        memories = self.db.execute("""SELECT
            COALESCE(SUM(category IN ('profile','personality')),0) profiles,
            COALESCE(SUM(category='memory'),0) memories FROM cognition_memories WHERE active=1""").fetchone()
        failed = self.db.execute('SELECT COUNT(*) FROM cognition_streams WHERE failures>0').fetchone()[0]
        error = self.db.execute("""SELECT last_error FROM cognition_streams WHERE failures>0
            ORDER BY last_failed_at DESC,account_id,kind,peer_id LIMIT 1""").fetchone()
        return {'pending_messages': int(row['messages']), 'pending_conversations': int(row['conversations']),
                'topics': int(self.db.execute('SELECT COUNT(*) FROM cognition_topics').fetchone()[0]),
                'topic_messages': int(self.db.execute('SELECT COUNT(*) FROM cognition_topic_messages').fetchone()[0]),
                'profile_entries': int(memories['profiles']), 'memory_entries': int(memories['memories']),
                'cache_version': self._cache_version(), 'failed_conversations': int(failed),
                'last_error': str(error['last_error']) if error is not None else ''}
