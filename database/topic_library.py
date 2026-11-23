"""管理话题卡片，按原始来源和当前对话条件检索。"""

import re
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice

from .cognition_state import CognitionState
from .hygiene import is_prompt_boilerplate, normalize_memory_content
from .jsonutil import ArchiveError, Object, dumps, objects
from .store import Store

Scope = tuple[str, str, str]
SOURCE_BATCH = 64


def terms(text: str) -> list[str]:
    words: list[str] = []
    for token in re.findall(r'[a-z0-9]{2,}|[\u3400-\u9fff]+', text[:550].lower()):
        if re.fullmatch(r'[\u3400-\u9fff]+', token):
            words.extend(token[i:i + size] for size in (4, 3, 2)
                         for i in range(len(token) - size + 1) if token[i:i + size] not in STOP)
        else:
            words.append(token)
    return list(dict.fromkeys(words))[:32]


STOP = frozenset('什么 怎么 这个 那个 一个 不是 可以 一下 这件 现在 你们 我们 为什么'.split())


@dataclass(frozen=True)
class RecallQuery:
    scope: Scope
    text: str
    recent_text: str
    participants: tuple[str, ...]
    anchors: tuple[str, ...]
    cutoff: int
    sent_at: int
    groups: frozenset[str] | None
    limit: int

    def accepts(self, row: sqlite3.Row) -> bool:
        return row['id'] <= self.cutoff and row['sent_at'] <= self.sent_at


class TopicLibrary:
    def __init__(self, state: CognitionState, archive: Store):
        self.state, self.archive = state, archive
        self.db = state.db

    def cards(self, scope: Scope, search: str, page: int) -> Object:
        rows = self.db.execute("""SELECT topic_id,name,summary,hidden,updated_at FROM cognition_cards
            WHERE account_id=? AND kind=? AND peer_id=? AND (instr(lower(name),lower(?))>0
            OR instr(lower(summary),lower(?))>0 OR ?='')
            ORDER BY updated_at DESC,topic_id LIMIT 21 OFFSET ?""", (*scope, search, search, search, page * 20))
        cards = list(rows)
        return {'cards': [dict(row) for row in cards[:20]], 'more': len(cards) > 20}

    def _card(self, scope: Scope, topic: str) -> sqlite3.Row:
        row = self.db.execute("""SELECT * FROM cognition_cards
            WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=?""", (*scope, topic)).fetchone()
        if row is None:
            raise ArchiveError('话题不存在于指定会话')
        return row

    def detail(self, scope: Scope, topic: str, page: int, memory_page: int = 0) -> Object:
        card = self._card(scope, topic)
        originals = list(islice(self._originals(scope, topic, by_score=False), page * 30, page * 30 + 31))
        rows = self.db.execute("""SELECT m.*,h.memory_id IS NOT NULL hidden FROM cognition_memories m
            LEFT JOIN cognition_hidden_memories h USING(memory_id)
            WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=? AND m.active=1
            ORDER BY importance DESC,updated_at DESC,memory_id""", (*scope, topic))
        entries = ({**self.state._memory_value(row), 'hidden': bool(row['hidden'])}
                   for row in rows if self._valid_evidence(scope, row))
        memories = list(islice(entries, memory_page * 30, memory_page * 30 + 31))
        return {'card': dict(card), 'originals': originals[:30], 'more': len(originals) > 30,
                'memories': memories[:30], 'memory_more': len(memories) > 30}

    def _originals(self, scope: Scope, topic: str, *, by_score: bool,
                   query: RecallQuery | None = None) -> Iterator[Object]:
        order = 't.score DESC,t.row_id DESC' if by_score else 't.row_id DESC'
        rows = self.db.execute(f"""SELECT t.* FROM cognition_topic_messages t
            JOIN cognition_pending p USING(account_id,kind,peer_id,message_id,row_id,sender_id)
            WHERE t.account_id=? AND t.kind=? AND t.peer_id=? AND t.topic_id=? AND p.revoked=0
            ORDER BY {order}""", (*scope, topic))
        while batch := rows.fetchmany(SOURCE_BATCH):
            originals = self._source_messages(scope, batch, query)
            for row in batch:
                original = originals.get(int(row['row_id']))
                if original is None or (original['message_id'], original['sender_id']) != (
                        row['message_id'], row['sender_id']):
                    continue
                yield {key: row[key] for key in ('message_id', 'source_ref', 'score', 'rationale')} | {
                    key: original[key] for key in ('sender_id', 'sender_name', 'text', 'sent_at')}

    def _source_messages(self, scope: Scope, rows: list[sqlite3.Row],
                         query: RecallQuery | None) -> dict[int, sqlite3.Row]:
        placeholders = ','.join('?' for _ in rows)
        boundary = ' AND id<=? AND sent_at<=?' if query else ''
        sources = self.archive.db.execute(f"""SELECT id,message_id,text,sender_id,sender_name,sent_at
            FROM messages WHERE account_id=? AND kind=? AND peer_id=? AND recalled=0
            AND id IN ({placeholders}){boundary}""",
            (*scope, *(int(row['row_id']) for row in rows),
             *((query.cutoff, query.sent_at) if query else ())))
        return {int(row['id']): row for row in sources}

    def _message(self, scope: Scope, row: sqlite3.Row | Object) -> sqlite3.Row | None:
        return self.archive.db.execute("""SELECT id,text,sender_id,sender_name,sent_at FROM messages
            WHERE id=? AND account_id=? AND kind=? AND peer_id=? AND message_id=? AND sender_id=? AND recalled=0""",
            (row['row_id'], *scope, row['message_id'], row['sender_id'])).fetchone()

    def _evidence_sources(self, scope: Scope, row: sqlite3.Row,
                          query: RecallQuery | None = None) -> list[sqlite3.Row] | None:
        evidence = objects(self.state._memory_value(row)['evidence'])
        if not evidence:
            return None
        sources: list[sqlite3.Row] = []
        for item in evidence:
            source = self._message(scope, item)
            if source is None or (query is not None and not query.accepts(source)):
                return None
            sources.append(source)
        return sources

    def _valid_evidence(self, scope: Scope, row: sqlite3.Row, query: RecallQuery | None = None) -> bool:
        return self._evidence_sources(scope, row, query) is not None

    def _duplicate_profile_notes(self, account_id: str, kind: str, peer_id: str) -> set[str]:
        rows = self.db.execute(
            "SELECT user_id, content FROM cognition_visible_memories "
            "WHERE account_id=? AND kind=? AND peer_id=? AND category IN ('profile','personality') AND user_id!=''",
            (account_id, kind, peer_id),
        ).fetchall()
        users_by_note: dict[str, set[str]] = {}
        for row in rows:
            norm = normalize_memory_content(str(row['content']))
            if norm:
                users_by_note.setdefault(norm, set()).add(str(row['user_id']))
        return {norm for norm, uids in users_by_note.items() if len(uids) >= 2}

    def update(self, scope: Scope, topic: str, change: Object) -> None:
        self._card(scope, topic)
        with self.state._transaction():
            self._apply(scope, topic, change)
            self.state._invalidate_cache()

    def _apply(self, scope: Scope, topic: str, change: Object) -> None:
        if set(change) == {'name'} and isinstance(name := change['name'], str) and 1 <= len(name.strip()) <= 120:
            self.db.execute("""INSERT INTO cognition_topic_controls(account_id,kind,peer_id,topic_id,name)
                VALUES (?,?,?,?,?) ON CONFLICT DO UPDATE SET name=excluded.name""", (*scope, topic, name.strip()))
        elif set(change) == {'hidden'} and type(hidden := change['hidden']) is bool:
            self.db.execute("""INSERT INTO cognition_topic_controls(account_id,kind,peer_id,topic_id,hidden)
                VALUES (?,?,?,?,?) ON CONFLICT DO UPDATE SET hidden=excluded.hidden""", (*scope, topic, hidden))
        elif set(change) == {'remove_message_id'} and isinstance(message := change['remove_message_id'], str):
            self._remove(scope, topic, message)
        elif set(change) == {'memory_id', 'memory_hidden'} and isinstance(memory := change['memory_id'], str) \
                and type(hidden := change['memory_hidden']) is bool:
            self._hide_memory(scope, topic, memory, hidden)
        else:
            raise ArchiveError('无效的记忆管理操作')

    def _remove(self, scope: Scope, topic: str, message: str) -> None:
        deleted = self.db.execute("""DELETE FROM cognition_topic_messages
            WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=? AND message_id=?""", (*scope, topic, message))
        if not deleted.rowcount and not self.state._excluded(scope, topic, message):
            raise ArchiveError('此消息未收录到该话题')
        self.db.execute('INSERT OR IGNORE INTO cognition_excluded_sources VALUES (?,?,?,?,?)', (*scope, topic, message))
        self.db.execute("""UPDATE cognition_memories SET active=0 WHERE account_id=? AND kind=? AND peer_id=?
            AND topic_id=? AND EXISTS (SELECT 1 FROM json_each(evidence_json) e
            WHERE json_extract(e.value,'$.message_id')=?)""", (*scope, topic, message))
        # 模型摘要也可能包含被移出的原句；待后续新证据重新归纳。
        self.db.execute("""UPDATE cognition_topics SET summary='',name='待重新归纳的话题'
            WHERE account_id=? AND kind=? AND peer_id=? AND topic_id=?""", (*scope, topic))
        self.state._reset_stages(scope)

    def _hide_memory(self, scope: Scope, topic: str, memory: str, hidden: bool) -> None:
        row = self.db.execute("""SELECT 1 FROM cognition_memories WHERE account_id=? AND kind=? AND peer_id=?
            AND topic_id=? AND memory_id=? AND active=1""", (*scope, topic, memory)).fetchone()
        if row is None:
            raise ArchiveError('该记忆不在当前话题中或来源已失效')
        self.db.execute('INSERT OR IGNORE INTO cognition_hidden_memories VALUES (?)' if hidden
                        else 'DELETE FROM cognition_hidden_memories WHERE memory_id=?', (memory,))

    def _topic_matches(self, query: RecallQuery) -> list[sqlite3.Row]:
        account, kind, peer = query.scope
        # 本群人物、引用和当前主题强相关；跨群只能靠主题文字匹配，不靠人物或群内消息 ID。
        groups, sources = self.state._group_sources(kind, query.groups, 'c.')
        scope_filter = '' if kind == 'group' else ' AND c.peer_id=?'
        text = query.text.strip()
        focus = terms(text)
        followup = len(text) <= 8 or re.search(r'^(那|所以|这个|它|刚才|前面|然后)', text)
        recent = terms(query.recent_text)[:16] if followup else []
        if not (focus or recent or query.anchors):
            return []
        return list(self.db.execute(f"""WITH scored AS (
            SELECT c.*, CASE WHEN c.peer_id=? AND EXISTS (SELECT 1 FROM cognition_topic_messages t
                WHERE t.account_id=c.account_id AND t.kind=c.kind AND t.peer_id=c.peer_id
                AND t.topic_id=c.topic_id AND t.message_id IN (SELECT value FROM json_each(?))) THEN 150 ELSE 0 END
            + COALESCE((SELECT SUM(length(value)*4) FROM json_each(?) WHERE instr(searchable,value)>0),0)
            + COALESCE((SELECT SUM(length(value)) FROM json_each(?) WHERE c.peer_id=? AND instr(searchable,value)>0),0)
            AS relevance FROM (SELECT c.*,lower(c.name || ' ' || c.summary || ' ' || COALESCE((
                SELECT group_concat(content,' ') FROM cognition_visible_memories m WHERE
                m.account_id=c.account_id AND m.kind=c.kind AND m.peer_id=c.peer_id AND m.topic_id=c.topic_id
                AND m.category='memory'),'')) searchable FROM cognition_cards c
                WHERE c.account_id=? AND c.kind=? AND c.hidden=0{scope_filter}{groups}) c)
            SELECT account_id,kind,peer_id,topic_id,name,summary,relevance FROM scored WHERE relevance>0
            ORDER BY relevance+(peer_id=?)*5 DESC,updated_at DESC,topic_id LIMIT 12""",
            (peer, _array(query.anchors), _array(focus), _array(recent), peer, account, kind,
             *((peer,) if kind != 'group' else ()), *sources, peer)))

    def _entries(self, scope: Scope, topic: str, query: RecallQuery) -> Iterator[Object]:
        dup_notes = self._duplicate_profile_notes(*scope)
        rows = self.db.execute("""SELECT * FROM cognition_visible_memories WHERE account_id=? AND kind=?
            AND peer_id=? AND topic_id=? AND (user_id='' OR user_id IN (SELECT value FROM json_each(?)))
            ORDER BY importance DESC,confidence DESC,updated_at DESC,memory_id""",
            (*scope, topic, _array(query.participants)))
        for row in rows:
            # 个人画像只给本会话，避免同一 QQ 在不同群里的画像被带到回复。
            if scope != query.scope and row['user_id']:
                continue
            sources = self._evidence_sources(scope, row, query)
            if sources is None:
                continue
            content = str(row['content'])
            if is_prompt_boilerplate(content, [str(s['text'] or '') for s in sources]):
                continue
            if str(row['category']) in {'profile', 'personality'} and normalize_memory_content(content) in dup_notes:
                continue
            yield self.state._memory_value(row)

    def recall_profiles(self, scope: Scope, participants: Sequence[str], cutoff: int,
                        sent_at: int, limit: int = 8) -> list[Object]:
        """精确召回当前对话在场参与者的同名会话画像/性格记录（不跨群，过滤重复及模板污染）。"""
        users = sorted({p for p in participants if isinstance(p, str) and p})
        if not users or limit <= 0:
            return []
        query = RecallQuery(scope, '', '', tuple(users), (), cutoff, sent_at, None, limit)
        dup_notes = self._duplicate_profile_notes(*scope)
        placeholders = ','.join('?' for _ in users)
        rows = self.db.execute(
            f"""SELECT * FROM cognition_visible_memories
                WHERE account_id=? AND kind=? AND peer_id=?
                  AND category IN ('profile','personality')
                  AND user_id IN ({placeholders})
                ORDER BY importance DESC,confidence DESC,updated_at DESC,memory_id""",
            (*scope, *users),
        ).fetchall()
        profiles: list[Object] = []
        seen: set[tuple[str, str]] = set()
        for row in rows:
            sources = self._evidence_sources(scope, row, query)
            if sources is None:
                continue
            content = str(row['content'])
            if is_prompt_boilerplate(content, [str(s['text'] or '') for s in sources]):
                continue
            if normalize_memory_content(content) in dup_notes:
                continue
            value = self.state._memory_value(row)
            key = (str(value.get('user_id', '')), str(value.get('content', '')))
            if key in seen:
                continue
            seen.add(key)
            profiles.append(value)
            if len(profiles) >= limit:
                break
        return profiles

    def recall(self, query: RecallQuery) -> tuple[Object, list[Object]]:
        cards: list[Object] = []
        notes: list[Object] = []
        profiles: list[Object] = []
        refs: list[Object] = []
        for row in self._topic_matches(query):
            scope = (str(row['account_id']), str(row['kind']), str(row['peer_id']))
            topic = str(row['topic_id'])
            if scope != query.scope and not self.archive.is_target(*scope):
                continue
            originals = list(islice(self._originals(scope, topic, by_score=True, query=query), 4))
            if not originals:
                continue
            entries = list(islice(self._entries(scope, topic, query), min(query.limit - len(notes) - len(profiles), 4)))
            if scope != query.scope and not entries:
                continue
            cards.append({key: row[key] for key in ('peer_id', 'kind', 'topic_id', 'name', 'relevance')})
            for entry in entries:
                (notes if entry['category'] == 'memory' else profiles).append(entry)
            # 跨群只使用有来源的非个人摘要，不向生成模型附上其他群的原句。
            if scope == query.scope:
                refs.extend({'kind': scope[1], 'peer_id': scope[2], 'message_id': item['message_id']}
                            for item in originals)
            if len(cards) >= min(query.limit, 6):
                break
        return ({'cache_version': self.state._cache_version(), 'topics': cards,
                 'memory_entries': notes, 'participant_profiles': profiles}, refs)


def _array(values: list[str] | tuple[str, ...]) -> str:
    return dumps(list(values))
