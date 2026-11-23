import os
import sqlite3
import time
from importlib.resources import files
from pathlib import Path

from .jsonutil import ArchiveError, Object, dumps, identifier, integer, obj


def segments(message: Object) -> list[Object]:
    value = message.get("message")
    if isinstance(value, str):
        return [{"type": "text", "data": {"text": value}}]
    if not isinstance(value, list):
        raise ArchiveError("消息缺少 message 数组或字符串")
    return [obj(item, "消息段") for item in value]


def plain_text(parts: list[Object]) -> str:
    return "".join(str(obj(part.get("data", {})).get("text", ""))
                   for part in parts if part.get("type") == "text")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA foreign_keys = ON")
            self.db.execute("PRAGMA journal_mode = WAL")
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version not in {0, 1}:
                raise ArchiveError(f"数据库版本 {version} 不受 v1 支持")
            self.db.executescript(files("database").joinpath("schema.sql").read_text())
        except (sqlite3.Error, ArchiveError):
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    def account(self, login: Object, version: Object) -> str:
        account = identifier(login.get("user_id"), "登录 QQ")
        with self.db:
            self.db.execute("""INSERT INTO accounts VALUES (?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET nickname=excluded.nickname,
                version=excluded.version, updated_at=excluded.updated_at""",
                            (account, str(login.get("nickname", "")),
                             str(version.get("app_version", "")), int(time.time())))
        return account

    def conversation(self, account: str, kind: str, peer: str, name: str = "") -> None:
        self.db.execute("""INSERT INTO conversations VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(account_id, kind, peer_id) DO UPDATE SET
            name=CASE WHEN excluded.name='' THEN conversations.name ELSE excluded.name END,
            updated_at=excluded.updated_at""", (account, kind, peer, name, int(time.time())))

    def target(self, account: str, kind: str, peer: str, name: str = "") -> None:
        with self.db:
            self.conversation(account, kind, peer, name)
            self.db.execute("INSERT OR IGNORE INTO targets VALUES (?, ?, ?)", (account, kind, peer))

    def is_target(self, account: str, kind: str, peer: str) -> bool:
        return self.db.execute("SELECT 1 FROM targets WHERE account_id=? AND kind=? AND peer_id=?",
                               (account, kind, peer)).fetchone() is not None

    def message(self, account: str, kind: str, peer: str, message: Object, source: str) -> bool:
        self._validate_scope(account, kind, peer, message)
        parts = segments(message)
        sender = obj(message.get("sender", {}), "发送者")
        message_id = identifier(message.get("message_id"), "消息 ID")
        now = int(time.time())
        values = (account, kind, peer, message_id, self._real_seq(message),
                  identifier(message.get("user_id", sender.get("user_id")), "发送者 QQ"),
                  str(sender.get("card") or sender.get("nickname", "")),
                  integer(message.get("time"), "消息时间"), plain_text(parts),
                  str(message.get("raw_message", "")), dumps(message), source, now, now)
        row = self.db.execute("""INSERT INTO messages
            (account_id,kind,peer_id,message_id,real_seq,sender_id,sender_name,sent_at,text,
             raw_message,raw_json,source,first_seen_at,updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING RETURNING id""", values).fetchone()
        if row is None:
            self._refresh_message(account, kind, peer, message_id, message, parts, source, now)
            return False
        self._segments(row[0], parts)
        self.db.execute("""UPDATE messages SET recalled=1 WHERE id=? AND EXISTS
            (SELECT 1 FROM events WHERE account_id=? AND kind=? AND peer_id=?
             AND json_extract(raw_json,'$.notice_type') IN ('group_recall','friend_recall')
             AND CAST(json_extract(raw_json,'$.message_id') AS TEXT)=?)""",
                        (row[0], account, kind, peer, message_id))
        return True

    @staticmethod
    def _validate_scope(account: str, kind: str, peer: str, message: Object) -> None:
        if message.get("self_id") is not None and str(message["self_id"]) != account:
            raise ArchiveError("响应账号与当前登录账号不符")
        if message.get("message_type") != kind:
            raise ArchiveError("返回的消息类型与目标会话不符")
        if kind == "group" and str(message.get("group_id")) != peer:
            raise ArchiveError("返回的群号与目标群不符")
        if kind == "private":
            sender = str(message.get("user_id"))
            if sender not in {account, peer}:
                raise ArchiveError("返回的私聊发送者与目标会话不符")
            if sender == account and message.get("target_id") is not None and str(message["target_id"]) != peer:
                raise ArchiveError("返回的私聊接收者与目标会话不符")

    @staticmethod
    def _real_seq(message: Object) -> str | None:
        value = message.get("real_seq")
        return str(value) if isinstance(value, (int, str)) and str(value) not in {"", "0"} else None

    def _segments(self, row_id: int, parts: list[Object]) -> None:
        self.db.executemany("INSERT INTO message_segments VALUES (?, ?, ?, ?)",
                            [(row_id, index, str(part.get("type", "")), dumps(part.get("data", {})))
                             for index, part in enumerate(parts)])

    def _refresh_message(self, account: str, kind: str, peer: str, message_id: str,
                         message: Object, parts: list[Object], source: str, now: int) -> None:
        row = self.db.execute("SELECT id,real_seq,raw_json,source FROM messages WHERE account_id=? AND kind=? AND peer_id=? AND message_id=?",
                              (account, kind, peer, message_id)).fetchone()
        if row is None:
            raise ArchiveError("消息写入冲突，无法确定重复记录")
        if row[1] and self._real_seq(message) and row[1] != self._real_seq(message):
            raise ArchiveError("发现消息短 ID 冲突，停止写入，保留已有记录")
        raw_json = dumps(message)
        if row[2] == raw_json and row[3] == source:
            return
        self.db.execute("""UPDATE messages SET real_seq=COALESCE(?,real_seq), text=?,
            raw_message=?,raw_json=?,source=?,updated_at=? WHERE id=?""",
                        (self._real_seq(message), plain_text(parts), str(message.get("raw_message", "")),
                         raw_json, source, now, row[0]))
        self.db.execute("DELETE FROM message_segments WHERE message_row_id=?", (row[0],))
        self._segments(row[0], parts)

    def start_run(self, account: str, kind: str, peer: str, cursor: str) -> int:
        with self.db:
            row = self.db.execute("""INSERT INTO sync_runs
                (account_id,kind,peer_id,started_at,cursor) VALUES (?,?,?,?,?) RETURNING id""",
                                  (account, kind, peer, int(time.time()), cursor)).fetchone()
            self.db.execute("""INSERT INTO sync_state VALUES (?,?,?,?,?,?)
                ON CONFLICT(account_id,kind,peer_id) DO UPDATE SET cursor=excluded.cursor,
                status=excluded.status,updated_at=excluded.updated_at""",
                            (account, kind, peer, cursor, "running", int(time.time())))
        return int(row[0])

    def save_page(self, run: int, account: str, kind: str, peer: str,
                  messages: list[Object], cursor: str) -> int:
        with self.db:
            inserted = sum(self.message(account, kind, peer, row, "history") for row in messages)
            self.db.execute("""UPDATE sync_runs SET pages=pages+1,fetched=fetched+?,
                inserted=inserted+?,cursor=? WHERE id=?""", (len(messages), inserted, cursor, run))
            self.db.execute("""INSERT INTO sync_state VALUES (?,?,?,?,?,?)
                ON CONFLICT(account_id,kind,peer_id) DO UPDATE SET cursor=excluded.cursor,
                status=excluded.status,updated_at=excluded.updated_at""",
                            (account, kind, peer, cursor, "running", int(time.time())))
        return inserted

    def finish_run(self, run: int, status: str, error: str | None = None) -> Object:
        with self.db:
            self.db.execute("UPDATE sync_runs SET status=?,error=?,finished_at=? WHERE id=?",
                            (status, error, int(time.time()), run))
            self.db.execute("""UPDATE sync_state SET status=?,updated_at=? WHERE
                (account_id,kind,peer_id)=(SELECT account_id,kind,peer_id FROM sync_runs WHERE id=?)""",
                            (status, int(time.time()), run))
        return dict(self.db.execute("SELECT * FROM sync_runs WHERE id=?", (run,)).fetchone())

    def cursor(self, account: str, kind: str, peer: str) -> str:
        row = self.db.execute("SELECT cursor FROM sync_state WHERE account_id=? AND kind=? AND peer_id=?",
                              (account, kind, peer)).fetchone()
        return str(row[0]) if row else "0"

    def save_capabilities(self, account: str, schemas: Object) -> None:
        with self.db:
            self.db.execute("DELETE FROM capabilities WHERE account_id=?", (account,))
            self.db.executemany("INSERT INTO capabilities VALUES (?,?,?,?,?)",
                                [(account, action, str(obj(schema).get("description", "")), dumps(schema), int(time.time()))
                                 for action, schema in schemas.items()])

    def stats(self) -> Object:
        rows = self.db.execute("""SELECT m.account_id,m.kind,m.peer_id,c.name,COUNT(*) AS messages,
            MIN(sent_at) AS oldest,MAX(sent_at) AS newest,SUM(recalled) AS recalled
            FROM messages m JOIN conversations c USING(account_id,kind,peer_id)
            GROUP BY m.account_id,m.kind,m.peer_id ORDER BY newest DESC""").fetchall()
        runs = self.db.execute("SELECT * FROM sync_runs ORDER BY id DESC LIMIT 10").fetchall()
        return {"schema_version": 1, "conversations": [dict(row) for row in rows],
                "recent_runs": [dict(row) for row in runs]}

    def query(self, account: str, kind: str, peer: str, limit: int,
              text: str | None = None, fts: str | None = None) -> list[Object]:
        sql = "SELECT * FROM messages WHERE account_id=? AND kind=? AND peer_id=?"
        params: list[str | int] = [account, kind, peer]
        if text:
            sql += " AND instr(text,?)>0"
            params.append(text)
        if fts:
            sql += " AND id IN (SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?)"
            params.append(fts)
        sql += " ORDER BY sent_at DESC,id DESC LIMIT ?"
        params.append(limit)
        return [dict(row) for row in self.db.execute(sql, params).fetchall()]
