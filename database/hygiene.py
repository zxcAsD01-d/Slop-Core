"""上下文与记忆污染巡检、模板幻觉识别及可逆净化工具。"""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from collections.abc import Sequence

from .cognition_state import CognitionState
from .jsonutil import Object, loads, objects
from .store import Store

# 0.8B/小模型在归纳记忆时偶尔会直接照抄系统提示词中的样例句子；仅当证据原文不含锚词时判为模板幻觉。
PROMPT_BOILERPLATE_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('喜欢合作地图', ('合作', '地图')),
    ('约在晚上八点', ('八点', '8点', '20:00', '20点')),
    ('集合时间定在晚上八点', ('八点', '8点', '20:00', '20点')),
)

_WHITESPACE_RE = re.compile(r'\s+')


def normalize_memory_content(text: str) -> str:
    return _WHITESPACE_RE.sub(' ', text).strip().casefold()


def is_prompt_boilerplate(content: str, evidence_texts: Sequence[str] = ()) -> bool:
    """判定记忆正文是否直接照抄了认知提示词样例，且引用原文并无对应语义支撑。"""
    clean = content.strip()
    if not clean:
        return False
    combined = ' '.join(t.strip() for t in evidence_texts if isinstance(t, str) and t.strip()).casefold()
    for cue, anchors in PROMPT_BOILERPLATE_CUES:
        if cue in clean:
            if not any(anchor.casefold() in combined for anchor in anchors):
                return True
    return False


def _fetch_evidence_texts(archive: Store, account_id: str, kind: str, peer_id: str,
                          evidence_json: str) -> tuple[bool, list[str]]:
    try:
        items = objects(loads(evidence_json), '记忆证据')
    except Exception:
        return False, []
    if not items:
        return False, []
    texts: list[str] = []
    for item in items:
        row_id = item.get('row_id')
        message_id = item.get('message_id')
        sender_id = item.get('sender_id')
        if type(row_id) is not int or not isinstance(message_id, str) or not isinstance(sender_id, str):
            return False, []
        row = archive.db.execute(
            'SELECT text FROM messages '
            'WHERE id=? AND account_id=? AND kind=? AND peer_id=? AND message_id=? AND sender_id=? AND recalled=0',
            (row_id, account_id, kind, peer_id, message_id, sender_id),
        ).fetchone()
        if row is None:
            return False, []
        texts.append(str(row[0] or ''))
    return True, texts


def audit_polluted_memories(cognition: CognitionState, archive: Store, account_id: str) -> Object:
    """巡检当前可见记忆中的模板幻觉、跨用户复制画像及失效证据引用。"""
    rows = cognition.db.execute(
        'SELECT memory_id, kind, peer_id, topic_id, category, user_id, content, evidence_json, updated_at '
        'FROM cognition_visible_memories WHERE account_id=? '
        'ORDER BY updated_at DESC, memory_id',
        (account_id,),
    ).fetchall()
    hidden_total = int(
        cognition.db.execute('SELECT COUNT(*) FROM cognition_hidden_memories').fetchone()[0]
    )
    profile_users: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        if str(row['category']) in {'profile', 'personality'} and str(row['user_id']).strip():
            norm = normalize_memory_content(str(row['content']))
            if norm:
                profile_users[(str(row['kind']), str(row['peer_id']), norm)].add(str(row['user_id']))

    dup_keys = {k for k, uids in profile_users.items() if len(uids) >= 2}
    polluted_items: list[Object] = []
    by_reason: dict[str, int] = defaultdict(int)
    polluted_ids: list[str] = []

    for row in rows:
        mid = str(row['memory_id'])
        kind = str(row['kind'])
        peer_id = str(row['peer_id'])
        category = str(row['category'])
        user_id = str(row['user_id'])
        content = str(row['content'])
        valid_src, ev_texts = _fetch_evidence_texts(archive, account_id, kind, peer_id, str(row['evidence_json']))

        reason = ''
        if not valid_src:
            reason = 'orphan_evidence'
        elif is_prompt_boilerplate(content, ev_texts):
            reason = 'prompt_boilerplate'
        elif category in {'profile', 'personality'} and user_id.strip():
            norm = normalize_memory_content(content)
            if (kind, peer_id, norm) in dup_keys:
                reason = 'cross_user_duplicate'

        if reason:
            by_reason[reason] += 1
            polluted_ids.append(mid)
            if len(polluted_items) < 80:
                polluted_items.append({
                    'memory_id': mid,
                    'kind': kind,
                    'peer_id': peer_id,
                    'topic_id': str(row['topic_id']),
                    'category': category,
                    'user_id': user_id,
                    'content': content[:160],
                    'reason': reason,
                    'updated_at': int(row['updated_at']),
                })

    return {
        'total_visible': len(rows),
        'hidden_total': hidden_total,
        'polluted_count': len(polluted_ids),
        'by_reason': dict(by_reason),
        'polluted_ids': polluted_ids,
        'items': polluted_items,
    }


def clean_polluted_memories(cognition: CognitionState, archive: Store, account_id: str,
                          *, dry_run: bool = False) -> Object:
    """将已识别的污染记忆可逆写入隐藏表并刷新记忆缓存，绝不删除原始聊天归档。"""
    report = audit_polluted_memories(cognition, archive, account_id)
    ids = [str(mid) for mid in report['polluted_ids']]
    hidden_added = 0
    if not dry_run and ids:
        with cognition._transaction():
            for mid in ids:
                try:
                    changed = cognition.db.execute(
                        'INSERT OR IGNORE INTO cognition_hidden_memories(memory_id) VALUES (?)',
                        (mid,),
                    ).rowcount
                    hidden_added += changed
                except sqlite3.IntegrityError:
                    continue
            if hidden_added:
                cognition._invalidate_cache()
    after = audit_polluted_memories(cognition, archive, account_id) if (not dry_run and hidden_added) else report
    return {
        'dry_run': dry_run,
        'hidden_added': hidden_added,
        'before_polluted': report['polluted_count'],
        'before_by_reason': report['by_reason'],
        'after': {k: v for k, v in after.items() if k != 'polluted_ids'},
    }
