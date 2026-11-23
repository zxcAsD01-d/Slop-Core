"""机器人状态、知识引用、回复注册库与持久任务队列。"""

import json
import os
import re
import sqlite3
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path

from .cognition_state import CognitionState
from .jsonutil import ArchiveError, Object, identifier
from .lexicon import LEXICON_SCHEMA, BotLexicon
from .presets import PRESET_QUICK_CANDIDATES
from .text_utils import ngrams

BOT_SCHEMA = """
CREATE TABLE IF NOT EXISTS bot_jobs (
    event_key TEXT PRIMARY KEY, account_id TEXT NOT NULL, group_id TEXT NOT NULL,
    message_id TEXT NOT NULL, sender_id TEXT NOT NULL, status TEXT NOT NULL
    CHECK(status IN ('queued','processing','sent','ignored','waiting_llm','dry_run','failed','uncertain')),
    error TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS bot_jobs_status_created ON bot_jobs(status, created_at);
CREATE TABLE IF NOT EXISTS bot_decisions (
    event_key TEXT PRIMARY KEY REFERENCES bot_jobs(event_key), method TEXT NOT NULL,
    target_user_id TEXT NOT NULL DEFAULT '', target_message_id TEXT NOT NULL DEFAULT '',
    context_refs_json TEXT NOT NULL, decision_json TEXT NOT NULL,
    status TEXT NOT NULL, created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_useful_messages (
    account_id TEXT NOT NULL, group_id TEXT NOT NULL, message_id TEXT NOT NULL,
    score INTEGER NOT NULL CHECK(score BETWEEN 0 AND 100), rationale TEXT NOT NULL,
    analyzer TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, updated_at INTEGER NOT NULL,
    PRIMARY KEY(account_id, group_id, message_id)
);
CREATE TABLE IF NOT EXISTS bot_reply_registry (
    id INTEGER PRIMARY KEY, trigger_text TEXT NOT NULL, kind TEXT NOT NULL
        CHECK(kind IN ('direct','quote','face','sticker','reaction')),
    payload_json TEXT NOT NULL, source TEXT NOT NULL, usage_count INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL,
    UNIQUE(trigger_text, kind, payload_json)
);
CREATE TABLE IF NOT EXISTS bot_global_reply_scenarios (
    reply_id INTEGER PRIMARY KEY REFERENCES bot_reply_registry(id) ON DELETE CASCADE,
    usage_scenario TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bot_group_replies (
    id INTEGER PRIMARY KEY, account_id TEXT NOT NULL, group_id TEXT NOT NULL,
    trigger_text TEXT NOT NULL, kind TEXT NOT NULL
        CHECK(kind IN ('direct','quote','face','sticker','reaction')),
    payload_json TEXT NOT NULL, source TEXT NOT NULL, usage_count INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL,
    UNIQUE(account_id, group_id, trigger_text, kind, payload_json)
);
CREATE INDEX IF NOT EXISTS bot_group_replies_scope ON
    bot_group_replies(account_id, group_id, usage_count DESC, id) WHERE enabled=1;
CREATE TABLE IF NOT EXISTS bot_phrase_candidates (
    group_id TEXT NOT NULL, phrase TEXT NOT NULL, frequency INTEGER NOT NULL, author_count INTEGER NOT NULL,
    source_message_ids_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
    updated_at INTEGER NOT NULL, PRIMARY KEY(group_id,phrase)
);
CREATE TABLE IF NOT EXISTS bot_group_phrase_cache (
    account_id TEXT NOT NULL, group_id TEXT NOT NULL, built_at INTEGER NOT NULL,
    examples_json TEXT NOT NULL, PRIMARY KEY(account_id,group_id)
);
CREATE TABLE IF NOT EXISTS bot_decision_cache (
    cache_key TEXT PRIMARY KEY, saved_at INTEGER NOT NULL, result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS bot_decision_cache_age ON bot_decision_cache(saved_at);
""" + LEXICON_SCHEMA + """
PRAGMA user_version = 1;
"""

@dataclass(frozen=True)
class BotJob:
    event_key: str
    account_id: str
    group_id: str
    message_id: str
    sender_id: str
    kind: str = "group"
    trigger: str = "mention"


@dataclass(frozen=True)
class ReplyOption:
    option_id: int
    trigger_text: str
    kind: str
    payload: Object
    usage_count: int
    usage_scenario: str = ''
    registry_scope: str = 'group'
    registry_id: int = 0


class BotState:
    def __init__(self, path: Path, *, recover_jobs: bool = False, seed_presets: bool = True):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        self.db = sqlite3.connect(path, timeout=30)
        try:
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys = ON")
            self.db.execute("PRAGMA journal_mode=WAL")
            version = int(self.db.execute("PRAGMA user_version").fetchone()[0])
            if version not in {0, 1}:
                raise ArchiveError(f"机器人数据库版本 {version} 不受支持")
            self.db.executescript(BOT_SCHEMA)
            with self.db:
                columns = {row[1] for row in self.db.execute("PRAGMA table_info(bot_jobs)")}
                if "kind" not in columns:
                    self.db.execute("ALTER TABLE bot_jobs ADD COLUMN kind TEXT NOT NULL DEFAULT 'group' "
                                    "CHECK(kind IN ('group','private'))")
                if "trigger" not in columns:
                    self.db.execute("ALTER TABLE bot_jobs ADD COLUMN trigger TEXT NOT NULL DEFAULT 'mention' "
                                    "CHECK(trigger IN ('mention','quote_bot','followup','ambient','proactive'))")
                if "reply_message_id" not in columns:
                    self.db.execute("ALTER TABLE bot_jobs ADD COLUMN reply_message_id TEXT NOT NULL DEFAULT ''")
            self._ensure_ambient_trigger_constraint()
            with self.db:
                self.db.execute("CREATE INDEX IF NOT EXISTS bot_jobs_queue_order ON "
                                "bot_jobs(status,(trigger!='mention'),created_at)")
                self.db.execute("CREATE INDEX IF NOT EXISTS bot_jobs_outbound ON "
                                "bot_jobs(account_id,group_id,reply_message_id) WHERE status='sent'")
            if recover_jobs:
                with self.db:
                    self.db.execute("UPDATE bot_jobs SET status='uncertain',error='进程中断，发送结果需人工核对',updated_at=? WHERE status='processing'", (int(time.time()),))
            self.cognition = CognitionState(self.db)
            self.lexicon = BotLexicon(self.db)
            if seed_presets and self.cognition.get_meta("preset_quick_candidates_seeded") != "1":
                self.seed_preset_quick_candidates()
                self.cognition.set_meta("preset_quick_candidates_seeded", "1")
        except (sqlite3.Error, ArchiveError):
            self.db.close()
            raise

    def seed_preset_quick_candidates(self) -> list[int]:
        """幂等写入内置预设快速候选（hyw、nb、666）。"""
        ids: list[int] = []
        for item in PRESET_QUICK_CANDIDATES:
            reply_id = self.add_global_reply(
                item.trigger,
                item.kind,
                dict(item.payload),
                item.usage_scenario,
                source="preset",
            )
            ids.append(reply_id)
        return ids

    def close(self) -> None:
        self.db.close()

    def _ensure_ambient_trigger_constraint(self) -> None:
        row = self.db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='bot_jobs'").fetchone()
        if row is None or ("'ambient'" in str(row[0]) and "'proactive'" in str(row[0])):
            return
        if self.db.in_transaction:
            self.db.commit()
        self.db.execute("PRAGMA foreign_keys = OFF")
        try:
            with self.db:
                self.db.execute("""CREATE TABLE bot_jobs_new (
                    event_key TEXT PRIMARY KEY, account_id TEXT NOT NULL, group_id TEXT NOT NULL,
                    message_id TEXT NOT NULL, sender_id TEXT NOT NULL, status TEXT NOT NULL
                    CHECK(status IN ('queued','processing','sent','ignored','waiting_llm','dry_run','failed','uncertain')),
                    error TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'group' CHECK(kind IN ('group','private')),
                    trigger TEXT NOT NULL DEFAULT 'mention' CHECK(trigger IN ('mention','quote_bot','followup','ambient','proactive')),
                    reply_message_id TEXT NOT NULL DEFAULT ''
                )""")
                self.db.execute("""INSERT INTO bot_jobs_new
                    (event_key,account_id,group_id,message_id,sender_id,status,error,created_at,updated_at,kind,trigger,reply_message_id)
                    SELECT event_key,account_id,group_id,message_id,sender_id,status,error,created_at,updated_at,kind,trigger,reply_message_id
                    FROM bot_jobs""")
                self.db.execute("DROP TABLE bot_jobs")
                self.db.execute("ALTER TABLE bot_jobs_new RENAME TO bot_jobs")
                self.db.execute("CREATE INDEX IF NOT EXISTS bot_jobs_status_created ON bot_jobs(status, created_at)")
        finally:
            self.db.execute("PRAGMA foreign_keys = ON")

    def invalidate_phrases(self, account: str, group: str) -> None:
        with self.db:
            self.db.execute('DELETE FROM bot_group_phrase_cache WHERE account_id=? AND group_id=?', (account, group))

    def enqueue(self, job: BotJob) -> bool:
        now = int(time.time())
        with self.db:
            inserted = self.db.execute("""INSERT OR IGNORE INTO bot_jobs
                                       (event_key,account_id,group_id,message_id,sender_id,status,error,created_at,updated_at,kind,trigger)
                                       VALUES (?,?,?,?,?,'queued','',?,?,?,?)""",
                                       (job.event_key, job.account_id, job.group_id, job.message_id,
                                        job.sender_id, now, now, job.kind, job.trigger)).rowcount
        return inserted == 1

    def queued(self, limit: int = 100) -> list[BotJob]:
        return [job for job, _ in self.queued_entries(limit)]

    def queued_entries(self, limit: int = 100) -> list[tuple[BotJob, int]]:
        if not 1 <= limit <= 1000:
            raise ArchiveError("机器人队列读取条数须在 1–1000 内")
        rows = self.db.execute(
            "SELECT event_key,account_id,group_id,message_id,sender_id,kind,trigger,created_at "
            "FROM bot_jobs WHERE status='queued' "
            "ORDER BY (trigger!='mention'),created_at,rowid LIMIT ?",
            (limit,),
        ).fetchall()
        return [(BotJob(*row[:7]), int(row[7])) for row in rows]

    def supersede_ambient(self, account_id: str, group_id: str, keep_event_key: str,
                          reason: str = '已合并至最新群聊快照') -> int:
        now = int(time.time())
        with self.db:
            return self.db.execute(
                "UPDATE bot_jobs SET status='ignored',error=?,updated_at=? "
                "WHERE account_id=? AND group_id=? AND status='queued' AND trigger='ambient' AND event_key!=?",
                (reason[:500], now, account_id, group_id, keep_event_key),
            ).rowcount

    def metrics(self) -> Object:
        counts = {str(row[0]): int(row[1]) for row in
                  self.db.execute("SELECT status,COUNT(*) FROM bot_jobs WHERE status IN ('queued','processing','failed','uncertain','waiting_llm') GROUP BY status")}
        return {"queued": counts.get("queued", 0),
                "processing": counts.get("processing", 0),
                "failed": counts.get("failed", 0),
                "waiting_llm": counts.get("waiting_llm", 0),
                "uncertain": counts.get("uncertain", 0)}

    def claim_job(self, event_key: str) -> bool:
        """仅允许一个处理者将待处理任务认领为执行中。"""
        with self.db:
            changed = self.db.execute(
                "UPDATE bot_jobs SET status='processing',error='',updated_at=? "
                "WHERE event_key=? AND status='queued'",
                (int(time.time()), event_key)).rowcount
        return changed == 1

    def job_status(self, event_key: str) -> str:
        row = self.db.execute('SELECT status FROM bot_jobs WHERE event_key=?', (event_key,)).fetchone()
        if row is None:
            raise ArchiveError("机器人任务不存在")
        return str(row['status'])

    def set_job(self, event_key: str, status: str, error: str = '', *, reply_message_id: str = '') -> None:
        allowed = {'processing', 'sent', 'ignored', 'waiting_llm', 'dry_run', 'failed', 'uncertain'}
        if status not in allowed:
            raise ArchiveError("机器人任务状态无效")
        with self.db:
            changed = self.db.execute("UPDATE bot_jobs SET status=?,error=?,updated_at=?,reply_message_id=? "
                                      "WHERE event_key=?", (status, error[:500], int(time.time()),
                                                           reply_message_id, event_key)).rowcount
        if changed != 1:
            raise ArchiveError("机器人任务不存在")

    def add_useful(self, account: str, group: str, message_id: str, score: int,
                   rationale: str, analyzer: str) -> None:
        if type(score) is not int or not 0 <= score <= 100 or not rationale.strip():
            raise ArchiveError("有用消息评分或依据无效")
        with self.db:
            self.db.execute("""INSERT INTO bot_useful_messages VALUES (?,?,?,?,?,?,1,?)
                ON CONFLICT(account_id,group_id,message_id) DO UPDATE SET score=excluded.score,
                rationale=excluded.rationale,analyzer=excluded.analyzer,active=1,updated_at=excluded.updated_at""",
                (account, group, message_id, score, rationale[:500], analyzer[:100], int(time.time())))

    def deactivate_useful(self, account: str, group: str, analyzer: str) -> int:
        with self.db:
            changed = self.db.execute(
                "UPDATE bot_useful_messages SET active=0,updated_at=? "
                "WHERE account_id=? AND group_id=? AND analyzer=? AND active=1",
                (int(time.time()), account, group, analyzer[:100]),
            ).rowcount
        return changed

    def useful_refs(self, account: str, groups: frozenset[str], limit: int = 20) -> list[tuple[str, str]]:
        if not groups:
            return []
        placeholders = ','.join('?' for _ in groups)
        rows = self.db.execute(
            f"SELECT group_id,message_id FROM bot_useful_messages WHERE account_id=? "
            f"AND group_id IN ({placeholders}) AND active=1 ORDER BY score DESC,updated_at DESC LIMIT ?",
            (account, *sorted(groups), limit)).fetchall()
        return [(str(row['group_id']), str(row['message_id'])) for row in rows]

    def add_reply(self, trigger: str, kind: str, payload: Object, source: str = 'manual', *,
                  account_id: str, group_id: str) -> int:
        if kind not in {'direct', 'quote', 'face', 'sticker', 'reaction'}:
            raise ArchiveError("回复注册类型无效")
        if not trigger.strip() or len(trigger) > 160:
            raise ArchiveError("触发短句不能为空且须在 160 字以内")
        self._validate_reply_payload(kind, payload)
        encoded = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
        if len(encoded.encode('utf-8')) > 4096:
            raise ArchiveError("回复注册内容超过 4 KB")
        key = (identifier(account_id, "机器人 QQ"), identifier(group_id, "回复群号"),
               trigger.strip(), kind, encoded)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO bot_group_replies "
                            "(account_id,group_id,trigger_text,kind,payload_json,source,created_at) "
                            "VALUES (?,?,?,?,?,?,?)", (*key, source[:100], int(time.time())))
            row = self.db.execute("SELECT id FROM bot_group_replies "
                                  "WHERE account_id=? AND group_id=? AND trigger_text=? "
                                  "AND kind=? AND payload_json=?", key).fetchone()
        if row is None:
            raise ArchiveError("回复注册失败")
        return int(row[0])

    @staticmethod
    def _validate_reply_payload(kind: str, payload: Object) -> None:
        if kind in {'direct', 'quote'}:
            text = payload.get('text')
            if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                raise ArchiveError("文本回复注册项须包含 1–2000 字回复文本")
        elif kind == 'face':
            face_id = payload.get('id')
            if isinstance(face_id, bool) or not isinstance(face_id, (str, int)) or not str(face_id).isdecimal() or int(face_id) > 1000:
                raise ArchiveError("QQ 表情注册项需要 0–1000 的表情 ID")
        elif kind == 'sticker':
            for key in ('emoji_id', 'emoji_package_id', 'key'):
                value = payload.get(key)
                if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,256}', value):
                    raise ArchiveError("贴图注册项需要有效的 emoji_id、emoji_package_id 和 key")
        elif kind == 'reaction':
            emoji_id = payload.get('emoji_id')
            if isinstance(emoji_id, bool) or not isinstance(emoji_id, (str, int)) or not str(emoji_id).isdecimal():
                raise ArchiveError("消息表情回应注册项需要数字 emoji_id")

    def replies_all(self, account_id: str, group_id: str, limit: int = 200) -> list[ReplyOption]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ArchiveError("回复注册项条数须为 1–500")
        rows = self.db.execute("SELECT id,trigger_text,kind,payload_json,usage_count FROM bot_group_replies "
                               "WHERE account_id=? AND group_id=? AND enabled=1 "
                               "ORDER BY usage_count DESC,id LIMIT ?", (account_id, group_id, limit))
        return self._reply_options(rows)

    def replies_for(self, account_id: str, group_id: str, trigger: str, limit: int = 200) -> list[ReplyOption]:
        """合并群级与全局登记项，按触发句相关性限制返回数量。"""
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ArchiveError("回复候选条数须为 1–500")
        query = ngrams(trigger)
        normalized = trigger.strip().casefold()

        def rank(row: sqlite3.Row) -> tuple[bool, float, int]:
            cue = ngrams(str(row['trigger_text']))
            score = len(query & cue) / (len(query) * len(cue)) ** .5 if query and cue else 0.0
            return str(row['trigger_text']).strip().casefold() != normalized, -score, int(row['id'])

        group_rows = self.db.execute("SELECT id,trigger_text,kind,payload_json,usage_count FROM bot_group_replies "
                                    "WHERE account_id=? AND group_id=? AND enabled=1", (account_id, group_id)).fetchall()
        global_rows = self.db.execute("""SELECT r.id,r.trigger_text,r.kind,r.payload_json,r.usage_count,
                COALESCE(s.usage_scenario,'') AS usage_scenario
                FROM bot_reply_registry r LEFT JOIN bot_global_reply_scenarios s ON s.reply_id=r.id
                WHERE r.enabled=1 AND s.reply_id IS NOT NULL ORDER BY r.id""").fetchall()
        local_options = self._reply_options(group_rows, registry_scope='group')
        global_start = max((option.option_id for option in local_options), default=0) + 1
        global_options = self._reply_options(global_rows, registry_scope='global', id_offset=global_start)
        options = (*local_options, *global_options)
        return nsmallest(limit, options,
                         key=lambda option: rank({'trigger_text': option.trigger_text, 'id': option.option_id}))

    def global_replies_all(self, limit: int = 200) -> list[ReplyOption]:
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ArchiveError("全局回复注册项条数须为 1–500")
        rows = self.db.execute("""SELECT r.id,r.trigger_text,r.kind,r.payload_json,r.usage_count,
                COALESCE(s.usage_scenario,'') AS usage_scenario
                FROM bot_reply_registry r LEFT JOIN bot_global_reply_scenarios s ON s.reply_id=r.id
                WHERE r.enabled=1 AND s.reply_id IS NOT NULL
                ORDER BY r.usage_count DESC,r.id LIMIT ?""", (limit,)).fetchall()
        return self._reply_options(rows, registry_scope='global')

    @staticmethod
    def _reply_options(rows: Iterable[sqlite3.Row], *, registry_scope: str = 'group',
                       id_offset: int = 0) -> list[ReplyOption]:
        result: list[ReplyOption] = []
        for index, row in enumerate(rows):
            row_id = int(row['id'])
            if row_id <= 0 or registry_scope not in {'group', 'global'}:
                raise ArchiveError("回复注册项 ID 超出可用范围")
            payload = json.loads(row['payload_json'])
            if not isinstance(payload, dict):
                raise ArchiveError("回复注册项内容格式无效")
            scenario = str(row['usage_scenario']) if 'usage_scenario' in row.keys() else ''
            option_id = id_offset + index if id_offset else row_id
            result.append(ReplyOption(option_id, str(row['trigger_text']), str(row['kind']),
                                      payload, int(row['usage_count']), scenario, registry_scope, row_id))
        return result

    def add_global_reply(self, trigger: str, kind: str, payload: Object, usage_scenario: str,
                         source: str = 'manual') -> int:
        if kind not in {'direct', 'quote', 'face', 'sticker', 'reaction'}:
            raise ArchiveError("回复注册类型无效")
        if not trigger.strip() or len(trigger) > 160:
            raise ArchiveError("触发短句不能为空且须在 160 字以内")
        scenario = usage_scenario.strip()
        if not 12 <= len(scenario) <= 600:
            raise ArchiveError("全局快捷回复须提供 12–600 字的适用场景")
        self._validate_reply_payload(kind, payload)
        encoded = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
        if len(encoded.encode('utf-8')) > 4096:
            raise ArchiveError("回复注册内容超过 4 KB")
        key = (trigger.strip(), kind, encoded)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO bot_reply_registry "
                            "(trigger_text,kind,payload_json,source,created_at) VALUES (?,?,?,?,?)",
                            (*key, source[:100], int(time.time())))
            row = self.db.execute("SELECT id FROM bot_reply_registry "
                                  "WHERE trigger_text=? AND kind=? AND payload_json=?", key).fetchone()
            if row is None:
                raise ArchiveError("全局回复注册失败")
            reply_id = int(row['id'])
            if reply_id <= 0:
                raise ArchiveError("全局回复注册项 ID 超出可用范围")
            self.db.execute("UPDATE bot_reply_registry SET enabled=1 WHERE id=?", (reply_id,))
            self.db.execute("""INSERT INTO bot_global_reply_scenarios(reply_id,usage_scenario)
                VALUES (?,?) ON CONFLICT(reply_id) DO UPDATE SET usage_scenario=excluded.usage_scenario""",
                (reply_id, scenario))
        return reply_id

    def save_phrase_candidate(self, phrase: str, frequency: int, author_count: int,
                              group_id: str, source_ids: list[str]) -> None:
        if (not phrase.strip() or not 2 <= len(phrase) <= 40
                or not 3 <= frequency <= 2000 or not 2 <= author_count <= frequency):
            raise ArchiveError("高频短句候选不满足筛选条件")
        if len(source_ids) != frequency or len(set(source_ids)) != len(source_ids):
            raise ArchiveError("短句证据引用无效")
        with self.db:
            self.db.execute("""INSERT INTO bot_phrase_candidates VALUES (?,?,?,?,?,'pending',?)
                ON CONFLICT(group_id,phrase) DO UPDATE SET frequency=excluded.frequency,
                author_count=excluded.author_count,source_message_ids_json=excluded.source_message_ids_json,
                updated_at=excluded.updated_at""",
                (group_id, phrase, frequency, author_count,
                 json.dumps(source_ids, ensure_ascii=False), int(time.time())))

    def phrase_candidates(self, group_id: str, limit: int = 100) -> list[Object]:
        if not 1 <= limit <= 500:
            raise ArchiveError("短句候选查询条数须在 1–500 内")
        rows = self.db.execute("SELECT group_id,phrase,frequency,author_count,source_message_ids_json,status,updated_at FROM bot_phrase_candidates WHERE group_id=? ORDER BY frequency DESC,updated_at DESC LIMIT ?", (group_id, limit)).fetchall()
        return [dict(row) for row in rows]

    def review_phrase(self, group_id: str, phrase: str, status: str) -> None:
        if status not in {"approved", "rejected"}:
            raise ArchiveError("短句审核状态无效")
        with self.db:
            changed = self.db.execute(
                "UPDATE bot_phrase_candidates SET status=?,updated_at=? "
                "WHERE group_id=? AND phrase=?",
                (status, int(time.time()), group_id, phrase),
            ).rowcount
        if changed != 1:
            raise ArchiveError("短句候选不存在")

    def phrase_patterns(self, groups: frozenset[str], limit: int = 50) -> list[Object]:
        if not groups:
            return []
        if not 1 <= limit <= 200:
            raise ArchiveError("短句模式条数须在 1–200 内")
        placeholders = ",".join("?" for _ in groups)
        query = ("SELECT group_id,phrase,frequency,author_count,status FROM bot_phrase_candidates "
                 "WHERE group_id IN (" + placeholders + ") AND status IN ('pending','approved') "
                 "ORDER BY CASE status WHEN 'approved' THEN 0 ELSE 1 END,frequency DESC,updated_at DESC LIMIT ?")
        rows = self.db.execute(query, (*sorted(groups), limit)).fetchall()
        return [dict(row) for row in rows]

    def record_decision(self, event_key: str, method: str, target_user: str, target_message: str,
                        context_refs: Object, decision: Object, status: str) -> None:
        with self.db:
            self.db.execute("""INSERT INTO bot_decisions VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(event_key) DO UPDATE SET method=excluded.method,
                target_user_id=excluded.target_user_id,target_message_id=excluded.target_message_id,
                context_refs_json=excluded.context_refs_json,decision_json=excluded.decision_json,
                status=excluded.status""",
                (event_key, method, target_user, target_message,
                 json.dumps(context_refs, ensure_ascii=False), json.dumps(decision, ensure_ascii=False),
                 status, int(time.time())))

    def increment_reply(self, account_id: str, group_id: str, option_id: int,
                        options: Sequence[ReplyOption] | None = None) -> None:
        with self.db:
            selected = next((option for option in options or () if option.option_id == option_id), None)
            if options is not None and selected is None:
                raise ArchiveError("快捷回复用量更新找不到当前注册项")
            if selected is not None and selected.registry_scope == 'global':
                self.db.execute("UPDATE bot_reply_registry SET usage_count=usage_count+1 "
                                "WHERE id=?", (selected.registry_id,))
            elif selected is not None:
                self.db.execute("UPDATE bot_group_replies SET usage_count=usage_count+1 "
                                "WHERE account_id=? AND group_id=? AND id=?",
                                (account_id, group_id, selected.registry_id))
            else:
                self.db.execute("UPDATE bot_group_replies SET usage_count=usage_count+1 "
                                "WHERE account_id=? AND group_id=? AND id=?",
                                (account_id, group_id, option_id))


