"""机器人会话接收、回复、自主插话与主动话题的数据库权限边界。"""

from __future__ import annotations

import sqlite3
import time

from . import foundation
from .jsonutil import ArchiveError
from .store import Store


def ensure_policy_tables(archive: Store) -> None:
    """初始化群组接收、回复、自主插话与主动话题权限策略表（仅在写入时调用）。"""
    with archive.db:
        archive.db.execute(
            """CREATE TABLE IF NOT EXISTS bot_group_policies (
                account_id TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'group',
                peer_id TEXT NOT NULL,
                receive_enabled INTEGER NOT NULL DEFAULT 1,
                reply_enabled INTEGER NOT NULL DEFAULT 0,
                ambient_enabled INTEGER NOT NULL DEFAULT 1,
                proactive_enabled INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY(account_id, kind, peer_id)
            )"""
        )
        cols = {
            str(r[1])
            for r in archive.db.execute("PRAGMA table_info(bot_group_policies)").fetchall()
        }
        if "ambient_enabled" not in cols:
            archive.db.execute(
                "ALTER TABLE bot_group_policies ADD COLUMN ambient_enabled INTEGER NOT NULL DEFAULT 1"
            )
        if "proactive_enabled" not in cols:
            archive.db.execute(
                "ALTER TABLE bot_group_policies ADD COLUMN proactive_enabled INTEGER NOT NULL DEFAULT 0"
            )
        archive.db.execute(
            """CREATE TABLE IF NOT EXISTS bot_policy_meta (
                account_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                PRIMARY KEY(account_id, key)
            )"""
        )


def is_strict_receive(archive: Store, account_id: str) -> bool:
    """是否开启“仅接收明确指定聊天信息”的严格白名单模式。"""
    try:
        row = archive.db.execute(
            "SELECT value FROM bot_policy_meta WHERE account_id=? AND key='strict_receive'",
            (account_id,),
        ).fetchone()
        return row is not None and str(row[0]) == "1"
    except sqlite3.OperationalError:
        return False


def set_strict_receive(archive: Store, account_id: str, enabled: bool) -> None:
    """切换账号级严格接收白名单模式。"""
    ensure_policy_tables(archive)
    with archive.db:
        archive.db.execute(
            "INSERT OR REPLACE INTO bot_policy_meta (account_id, key, value) VALUES (?, 'strict_receive', ?)",
            (account_id, "1" if enabled else "0"),
        )


def _group_policy_flags(
    archive: Store,
    account_id: str,
    kind: str,
    peer_id: str,
) -> tuple[bool, bool, bool, bool] | None:
    try:
        row = archive.db.execute(
            "SELECT receive_enabled, reply_enabled, ambient_enabled, proactive_enabled FROM bot_group_policies "
            "WHERE account_id=? AND kind=? AND peer_id=?",
            (account_id, kind, peer_id),
        ).fetchone()
        if row is not None:
            return (
                bool(int(row[0])),
                bool(int(row[1])),
                bool(int(row[2])),
                bool(int(row[3])),
            )
    except sqlite3.OperationalError:
        try:
            row = archive.db.execute(
                "SELECT receive_enabled, reply_enabled FROM bot_group_policies "
                "WHERE account_id=? AND kind=? AND peer_id=?",
                (account_id, kind, peer_id),
            ).fetchone()
            if row is not None:
                return bool(int(row[0])), bool(int(row[1])), True, False
        except sqlite3.OperationalError:
            pass
    return None


def _group_policy(
    archive: Store,
    account_id: str,
    kind: str,
    peer_id: str,
) -> tuple[bool, bool] | None:
    flags = _group_policy_flags(archive, account_id, kind, peer_id)
    return (flags[0], flags[1]) if flags is not None else None


def can_receive_chat(archive: Store, account_id: str, kind: str, peer_id: str) -> bool:
    """判断指定会话是否允许接收聊天消息并归档。"""
    policy = _group_policy(archive, account_id, kind, peer_id)
    if policy is not None:
        return policy[0]
    if is_strict_receive(archive, account_id):
        return False
    return True


def set_receive_chat(
    archive: Store,
    account_id: str,
    kind: str,
    peer_id: str,
    enabled: bool,
) -> None:
    """设置是否接收指定会话的消息；关闭接收时级联取消该群的回复、插话与主动话题授权。"""
    if kind not in {"group", "private"}:
        raise ArchiveError("会话类型无效")
    ensure_policy_tables(archive)
    now = int(time.time())
    if enabled:
        archive.target(account_id, kind, peer_id)
        with archive.db:
            archive.db.execute(
                """INSERT INTO bot_group_policies
                   (account_id, kind, peer_id, receive_enabled, reply_enabled, ambient_enabled, proactive_enabled, updated_at)
                   VALUES (?, ?, ?, 1, 0, 1, 0, ?)
                   ON CONFLICT(account_id, kind, peer_id) DO UPDATE SET
                   receive_enabled=1, ambient_enabled=1, updated_at=excluded.updated_at""",
                (account_id, kind, peer_id, now),
            )
    else:
        with archive.db:
            archive.db.execute(
                "DELETE FROM targets WHERE account_id=? AND kind=? AND peer_id=?",
                (account_id, kind, peer_id),
            )
            archive.db.execute(
                """INSERT INTO bot_group_policies
                   (account_id, kind, peer_id, receive_enabled, reply_enabled, ambient_enabled, proactive_enabled, updated_at)
                   VALUES (?, ?, ?, 0, 0, 0, 0, ?)
                   ON CONFLICT(account_id, kind, peer_id) DO UPDATE SET
                   receive_enabled=0, reply_enabled=0, ambient_enabled=0, proactive_enabled=0, updated_at=excluded.updated_at""",
                (account_id, kind, peer_id, now),
            )


def set_reply_allowed_group(
    archive: Store,
    account_id: str,
    group_id: str,
    enabled: bool,
) -> None:
    """在已指定接收的群聊中开启或关闭允许回复权限；关闭回复时级联关闭主动发起话题。"""
    if enabled and (
        not can_receive_chat(archive, account_id, "group", group_id)
        or not archive.is_target(account_id, "group", group_id)
    ):
        raise ArchiveError("只能在已指定接收的群聊中开启允许回复")
    ensure_policy_tables(archive)
    now = int(time.time())
    val = 1 if enabled else 0
    is_target = 1 if archive.is_target(account_id, "group", group_id) else 0
    with archive.db:
        archive.db.execute(
            """INSERT INTO bot_group_policies
               (account_id, kind, peer_id, receive_enabled, reply_enabled, ambient_enabled, proactive_enabled, updated_at)
               VALUES (?, 'group', ?, ?, ?, ?, 0, ?)
               ON CONFLICT(account_id, kind, peer_id) DO UPDATE SET
               reply_enabled=excluded.reply_enabled,
               proactive_enabled=CASE WHEN excluded.reply_enabled=0 THEN 0 ELSE proactive_enabled END,
               updated_at=excluded.updated_at""",
            (account_id, group_id, is_target, val, is_target, now),
        )


def set_ambient_allowed_group(
    archive: Store,
    account_id: str,
    group_id: str,
    enabled: bool,
) -> None:
    """在已指定接收的群聊中开启或关闭自主插话（无 @ 判断）权限。"""
    if enabled and (
        not can_receive_chat(archive, account_id, "group", group_id)
        or not archive.is_target(account_id, "group", group_id)
    ):
        raise ArchiveError("只能在已指定接收的群聊中开启自主插话")
    ensure_policy_tables(archive)
    now = int(time.time())
    existing = _group_policy_flags(archive, account_id, "group", group_id)
    reply_val = 1 if (existing and existing[1]) else 0
    proactive_val = 1 if (existing and existing[3] and reply_val) else 0
    is_target = 1 if archive.is_target(account_id, "group", group_id) else 0
    with archive.db:
        archive.db.execute(
            """INSERT INTO bot_group_policies
               (account_id, kind, peer_id, receive_enabled, reply_enabled, ambient_enabled, proactive_enabled, updated_at)
               VALUES (?, 'group', ?, ?, ?, ?, ?, ?)
               ON CONFLICT(account_id, kind, peer_id) DO UPDATE SET
               ambient_enabled=excluded.ambient_enabled, updated_at=excluded.updated_at""",
            (account_id, group_id, is_target, reply_val, 1 if enabled else 0, proactive_val, now),
        )


def set_proactive_allowed_group(
    archive: Store,
    account_id: str,
    group_id: str,
    enabled: bool,
) -> None:
    """在已开启回复权限的群聊中开启或关闭主动话题发起权限。"""
    if enabled and not can_send_group(archive, account_id, group_id):
        raise ArchiveError("只能先开启群内允许回复，才能启用主动话题发起")
    ensure_policy_tables(archive)
    now = int(time.time())
    existing = _group_policy_flags(archive, account_id, "group", group_id)
    ambient_val = 1 if (existing is None or existing[2]) else 0
    reply_val = 1 if (existing and existing[1]) or can_send_group(archive, account_id, group_id) else 0
    is_target = 1 if archive.is_target(account_id, "group", group_id) else 0
    with archive.db:
        archive.db.execute(
            """INSERT INTO bot_group_policies
               (account_id, kind, peer_id, receive_enabled, reply_enabled, ambient_enabled, proactive_enabled, updated_at)
               VALUES (?, 'group', ?, ?, ?, ?, ?, ?)
               ON CONFLICT(account_id, kind, peer_id) DO UPDATE SET
               proactive_enabled=excluded.proactive_enabled, updated_at=excluded.updated_at""",
            (account_id, group_id, is_target, reply_val, ambient_val, 1 if enabled else 0, now),
        )


def can_ambient_group(archive: Store | None, account_id: str, group_id: str) -> bool:
    """判断该群在自主引擎下是否允许无 @ 语境评估插话。"""
    if archive is None:
        return False
    flags = _group_policy_flags(archive, account_id, "group", group_id)
    if flags is not None:
        return flags[0] and flags[2] and can_preview_group(archive, account_id, group_id)
    return can_preview_group(archive, account_id, group_id)


def can_proactive_group(
    archive: Store | None,
    account_id: str,
    group_id: str,
    live_since: int = 0,
) -> bool:
    """判断该群是否允许冷场主动发起话题。"""
    if archive is None:
        return False
    flags = _group_policy_flags(archive, account_id, "group", group_id)
    if flags is None:
        return False
    receive_ok, reply_ok, _, proactive_ok = flags
    return (
        receive_ok
        and reply_ok
        and proactive_ok
        and can_send_group(archive, account_id, group_id, live_since)
    )


def configured_proactive_groups(
    archive: Store,
    account_id: str,
    send_enabled: bool,
    live_since: int = 0,
) -> list[str]:
    """列出当前账号允许冷场主动发起话题的群号列表。"""
    if not send_enabled:
        return []
    try:
        rows = archive.db.execute(
            "SELECT peer_id FROM bot_group_policies "
            "WHERE account_id=? AND kind='group' AND receive_enabled=1 AND reply_enabled=1 AND proactive_enabled=1",
            (account_id,),
        ).fetchall()
        candidates = [str(row[0]) for row in rows]
    except sqlite3.OperationalError:
        return []
    return sorted(gid for gid in candidates if can_proactive_group(archive, account_id, gid, live_since))


def learning_access(archive: Store) -> dict[str, frozenset[str]]:
    """返回各账号拥有只读学习或已开启接收权限的群号集合。"""
    accounts: dict[str, set[str]] = {}
    for account_id, group_id in archive.db.execute(
        "SELECT account_id,group_id FROM bot_learning_groups"
    ):
        accounts.setdefault(str(account_id), set()).add(str(group_id))
    try:
        for account_id, peer_id in archive.db.execute(
            "SELECT account_id,peer_id FROM bot_group_policies WHERE kind='group' AND receive_enabled=1"
        ):
            accounts.setdefault(str(account_id), set()).add(str(peer_id))
    except sqlite3.OperationalError:
        pass
    return {account: frozenset(groups) for account, groups in accounts.items()}


def cognition_groups(archive: Store, account_id: str) -> frozenset[str]:
    """返回指定账号允许进入认知管线的群号集合。"""
    rows = archive.db.execute(
        "SELECT group_id FROM bot_learning_groups WHERE account_id=?",
        (account_id,),
    )
    base = {str(row["group_id"]) for row in rows}
    try:
        dynamic = archive.db.execute(
            "SELECT peer_id FROM bot_group_policies WHERE account_id=? AND kind='group' AND receive_enabled=1",
            (account_id,),
        ).fetchall()
        base |= {str(row[0]) for row in dynamic}
    except sqlite3.OperationalError:
        pass
    return frozenset(base)


def can_preview_group(archive: Store, account_id: str, group_id: str) -> bool:
    """判断指定群是否允许进入回复决策与试跑预览。"""
    policy = _group_policy(archive, account_id, "group", group_id)
    if policy is not None:
        receive_ok, reply_ok = policy
        if not receive_ok:
            return False
        if not archive.is_target(account_id, "group", group_id):
            return False
        return reply_ok or group_id in cognition_groups(archive, account_id)
    if is_strict_receive(archive, account_id):
        return False
    return (
        archive.is_target(account_id, "group", group_id)
        and group_id in cognition_groups(archive, account_id)
    )


def can_send_group(
    archive: Store | None,
    account_id: str,
    group_id: str,
    live_since: int = 0,
) -> bool:
    """判断指定群是否已在数据库策略中明确开启真实发送权限。"""
    _ = live_since
    if archive is None:
        return False
    policy = _group_policy(archive, account_id, "group", group_id)
    if policy is None:
        return False
    receive_ok, reply_ok = policy
    return receive_ok and reply_ok and archive.is_target(account_id, "group", group_id)


def configured_live_groups(
    archive: Store,
    account_id: str,
    send_enabled: bool,
    live_since: int = 0,
) -> list[str]:
    """返回当前账号在全局发送开启条件下允许真实发言的群号列表。"""
    if not send_enabled:
        return []
    try:
        rows = archive.db.execute(
            "SELECT peer_id FROM bot_group_policies "
            "WHERE account_id=? AND kind='group' AND receive_enabled=1 AND reply_enabled=1",
            (account_id,),
        ).fetchall()
        candidates = {str(row[0]) for row in rows}
    except sqlite3.OperationalError:
        return []
    return sorted(gid for gid in candidates if can_send_group(archive, account_id, gid, live_since))


def grant_learning_group(archive: Store, account_id: str, group_id: str) -> None:
    """授权本地模型只读学习已纳入归档的指定群。"""
    if not archive.is_target(account_id, "group", group_id):
        raise ArchiveError("请先将学习群纳入当前账号归档")
    foundation.initialize(archive)
    with archive.db:
        archive.db.execute(
            "INSERT OR IGNORE INTO bot_learning_groups(account_id,group_id) VALUES (?,?)",
            (account_id, group_id),
        )


# 原生 WebUI 的调试器共享本机登录。只允许明确无写入的只读动作。
DEBUG_READS = frozenset(
    """
get_login_info get_status get_version_info get_friend_list get_group_list get_recent_contact
get_group_info get_group_member_list get_group_member_info get_group_honor_info get_stranger_info
get_friends_with_category get_unidirectional_friend_list get_group_msg_history get_friend_msg_history
get_forward_msg get_msg can_send_image can_send_record get_group_at_all_remain get_essence_msg_list
get_group_file_system_info get_group_root_files get_group_files_by_folder get_group_file_url
get_private_file_url get_group_system_msg get_group_info_ex get_group_detail_info get_group_shut_list
_get_group_notice get_qun_album_list get_group_album_media_list nc_get_packet_status nc_get_user_status
get_emoji_likes fetch_emoji_like get_online_clients get_guild_list get_collection_list get_group_signed_list
""".split()
)
