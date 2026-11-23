"""从归档派生群活跃度与人物来源。"""

from .jsonutil import ArchiveError, Object
from .store import Store

SCHEMA = (
    """CREATE INDEX IF NOT EXISTS foundation_active_group_senders
       ON messages(account_id,peer_id,sender_id,sent_at DESC,id DESC,sender_name)
       WHERE kind='group' AND recalled=0""",
    """CREATE VIEW IF NOT EXISTS foundation_group_people AS
       SELECT account_id,peer_id AS group_id,sender_id AS user_id,
              COUNT(*) AS messages,MIN(sent_at) AS first_at,MAX(sent_at) AS last_at
       FROM messages WHERE kind='group' AND recalled=0
       GROUP BY account_id,peer_id,sender_id""",
    """CREATE VIEW IF NOT EXISTS foundation_group_activity AS
       SELECT account_id,group_id,SUM(messages) AS messages,COUNT(*) AS people,
              MIN(first_at) AS first_at,MAX(last_at) AS last_at
       FROM foundation_group_people GROUP BY account_id,group_id""",
)

SCOPE_NAME = """COALESCE((SELECT m.sender_name FROM messages m
    WHERE m.account_id=p.account_id AND m.peer_id=p.group_id AND m.sender_id=p.user_id
      AND m.kind='group' AND m.recalled=0 AND m.sender_name<>''
    ORDER BY m.sent_at DESC,m.id DESC LIMIT 1),'') AS display_name"""


def initialize(archive: Store) -> None:
    """在原库安装索引及实时视图，可重复执行并兼容外层事务。"""
    db = archive.db
    db.execute("SAVEPOINT foundation_schema")
    try:
        for statement in SCHEMA:
            db.execute(statement)
        db.execute("RELEASE SAVEPOINT foundation_schema")
    except BaseException:
        db.execute("ROLLBACK TO SAVEPOINT foundation_schema")
        db.execute("RELEASE SAVEPOINT foundation_schema")
        raise


def summary(archive: Store, account_id: str) -> Object:
    """返回当前账号的群归档汇总，人物按 QQ 号跨群去重。"""
    rows = archive.db.execute("""WITH people AS (
           SELECT COUNT(DISTINCT user_id) AS total FROM foundation_group_people WHERE account_id=:account
       ), activity AS (
           SELECT * FROM foundation_group_activity WHERE account_id=:account
       ) SELECT c.peer_id AS group_id,c.name,COALESCE(a.messages,0) AS messages,
              COALESCE(a.people,0) AS people,a.first_at,a.last_at,people.total
       FROM conversations c LEFT JOIN activity a ON a.group_id=c.peer_id CROSS JOIN people
       WHERE c.account_id=:account AND c.kind='group'
       ORDER BY a.last_at DESC,c.peer_id""", {"account": account_id}).fetchall()
    groups: list[Object] = [{key: row[key] for key in (
        "group_id", "name", "messages", "people", "first_at", "last_at")} for row in rows]
    return {"groups": len(groups), "people": int(rows[0]["total"]) if rows else 0,
            "messages": sum(int(row["messages"]) for row in rows), "conversations": groups}


def group_people(archive: Store, account_id: str, group_id: str, limit: int = 100) -> list[Object]:
    """按最新发言排序，显示群内最近的有效显示名。"""
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ArchiveError("人物查询条数须在 1–500 内")
    rows = archive.db.execute(f"""SELECT p.group_id,p.user_id,p.messages,p.first_at,p.last_at,{SCOPE_NAME}
        FROM foundation_group_people p WHERE p.account_id=? AND p.group_id=?
        ORDER BY p.last_at DESC,p.user_id LIMIT ?""", (account_id, group_id, limit))
    return [dict(row) for row in rows]


def person(archive: Store, account_id: str, user_id: str) -> Object | None:
    """按 QQ 号查找人物在当前账号各群的已观察来源。"""
    rows = archive.db.execute(f"""SELECT p.group_id,c.name AS group_name,p.messages,p.first_at,p.last_at,{SCOPE_NAME}
        FROM foundation_group_people p JOIN conversations c
            ON c.account_id=p.account_id AND c.kind='group' AND c.peer_id=p.group_id
        WHERE p.account_id=? AND p.user_id=? ORDER BY p.last_at DESC,p.group_id""", (account_id, user_id)).fetchall()
    if not rows:
        return None
    sources: list[Object] = [dict(row) for row in rows]
    return {"user_id": user_id, "messages": sum(int(row["messages"]) for row in rows), "sources": sources}
