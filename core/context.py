"""从原始归档构造统一决策上下文。"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field

from database.bot_state import BotJob, BotState
from database.cognition_source import message_ref
from database.jsonutil import ArchiveError, Object, loads, obj, objects
from database.policy import can_preview_group, cognition_groups
from database.store import Store, segments
from database.topic_library import RecallQuery, TopicLibrary

from .persona import BotIdentity
from .phrases import GroupPhraseBook

RECENT_LIMIT = 5
MENTION_LIMIT = 3
USEFUL_LIMIT = 20


@dataclass(frozen=True)
class QuotedMessage:
    message_id: str
    sender_id: str
    sender_name: str
    text: str

    def as_json(self, account_id: str, kind: str, peer_id: str) -> Object:
        return {"message_id": self.message_id,
                "source_ref": message_ref(account_id, kind, peer_id, self.message_id),
                "sender_id": self.sender_id, "sender_name": self.sender_name,
                "text": self.text, "is_bot": self.sender_id == account_id}


@dataclass(frozen=True)
class ContextMessage:
    group_id: str
    message_id: str
    sender_id: str
    sender_name: str
    sent_at: int
    text: str
    reasons: tuple[str, ...]
    account_id: str = ''
    kind: str = 'group'
    quoted_messages: tuple[QuotedMessage, ...] = ()
    reply_trigger: str | None = None

    def as_json(self) -> Object:
        return {"account_id": self.account_id, "kind": self.kind, "peer_id": self.group_id,
                "source_ref": message_ref(self.account_id, self.kind, self.group_id, self.message_id),
                "group_id": self.group_id if self.kind == 'group' else '',
                "message_id": self.message_id, "sender_id": self.sender_id,
                "sender_name": self.sender_name, "sent_at": self.sent_at,
                "is_bot": bool(self.account_id) and self.sender_id == self.account_id,
                "quoted_messages": [quote.as_json(self.account_id, self.kind, self.group_id)
                                    for quote in self.quoted_messages],
                "text": self.text, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class BotContext:
    account_id: str
    group_id: str
    incoming: ContextMessage
    recent: tuple[ContextMessage, ...]
    mentions: tuple[ContextMessage, ...]
    useful: tuple[ContextMessage, ...]
    frequent_phrases: tuple[str, ...]
    kind: str = "group"
    knowledge: Object = field(default_factory=dict)
    identity: BotIdentity | None = None
    trigger: str = 'mention'
    phrase_examples: tuple[Object, ...] = ()
    expression_examples: tuple[Object, ...] = ()
    lexicon_hits: tuple[Object, ...] = ()
    kev_addressee_candidates: tuple[Object, ...] = ()
    kev_addressee_distribution: tuple[Object, ...] = ()

    def as_json(self) -> Object:
        result: Object = {"account_id": self.account_id, "conversation_kind": self.kind,
                "interaction_trigger": self.trigger,
                "peer_id": self.group_id, "group_id": self.group_id if self.kind == "group" else "",
                "bot_identity": (self.identity or BotIdentity(self.account_id)).as_json(),
                "incoming_message_id": self.incoming.message_id,
                "incoming": self.incoming.as_json(),
                "recent_messages": [message.as_json() for message in self.recent],
                "recent_at_messages": [message.as_json() for message in self.mentions],
                "useful_messages": [message.as_json() for message in self.useful],
                "frequent_phrases": list(self.frequent_phrases),
                "group_phrase_examples": list(self.phrase_examples),
                "topics": self.knowledge.get('topics', []),
                "participant_profiles": self.knowledge.get('participant_profiles', []),
                "memory_entries": self.knowledge.get('memory_entries', []),
                "decision_cache_version": self.knowledge.get('cache_version', 0)}
        if self.expression_examples:
            result['group_expression_examples'] = list(self.expression_examples)
        if self.lexicon_hits:
            result['lexicon_hits'] = list(self.lexicon_hits)
        if self.kev_addressee_candidates:
            result['kev_addressee_candidates'] = list(self.kev_addressee_candidates)
        return result

    def context_refs(self) -> Object:
        refs: Object = {"incoming": self.incoming.message_id,
                "recent": [message.message_id for message in self.recent],
                "mentions": [message.message_id for message in self.mentions],
                "useful": [message.message_id for message in self.useful],
                "memory_ids": [item['memory_id'] for key in ('memory_entries', 'participant_profiles')
                               for item in objects(self.knowledge.get(key, []))],
                "sources": [message.as_json()['source_ref'] for message in
                            (self.incoming, *self.recent, *self.mentions, *self.useful)],
                "decision_cache_version": self.knowledge.get('cache_version', 0)}
        if self.lexicon_hits:
            refs['lexicon_ids'] = [int(item['lexicon_id']) for item in self.lexicon_hits if 'lexicon_id' in item]
        if self.kev_addressee_distribution:
            refs['kev_addressee_probability_distribution'] = list(self.kev_addressee_distribution)
        return refs


class ContextBuilder:
    def __init__(self, archive: Store, state: BotState, learning_groups: frozenset[str] = frozenset()):
        self.archive, self.state, self.learning_groups = archive, state, learning_groups
        self.phrase_book = GroupPhraseBook(archive, state)

    def build(self, job: BotJob, *, memory_limit: int | None = None,
              include_expressions: bool = False, recent_limit: int = RECENT_LIMIT,
              ambient_recall: bool = False) -> BotContext:
        if job.kind == "group" and not can_preview_group(self.archive, job.account_id, job.group_id):
            raise ArchiveError("该群没有机器人决策访问权限")
        if job.kind == "private" and not self.archive.is_target(job.account_id, job.kind, job.group_id):
            raise ArchiveError("私聊会话未授权")
        incoming_row = self._message(job, job.message_id)
        if incoming_row is None:
            raise ArchiveError("触发消息不在原始归档中")
        cutoff = int(incoming_row['id'])
        incoming = self._snapshot_message(incoming_row, "incoming", cutoff)
        if incoming.sender_id != job.sender_id or incoming.sender_id == job.account_id:
            raise ArchiveError("触发消息必须来自对应的其他发言者")
        if job.kind == "private" and (incoming.sender_id != job.group_id or job.account_id == job.group_id):
            raise ArchiveError("私聊触发消息必须来自当前联系人")
        if job.kind == "group" and job.trigger == 'mention' and not self._mentions_bot(job):
            raise ArchiveError("只处理明确 @ 机器人的群消息")
        effective_recent_limit = max(1, recent_limit)
        recent_rows = self._rows(
            "SELECT * FROM messages WHERE account_id=? AND kind=? AND peer_id=? "
            "AND recalled=0 AND id<=? AND (sent_at<? OR (sent_at=? AND id<=?)) "
            "ORDER BY sent_at DESC,id DESC LIMIT ?",
            (job.account_id, job.kind, job.group_id, incoming_row['id'], incoming.sent_at,
             incoming.sent_at, incoming_row['id'], effective_recent_limit))
        mention_rows = self._rows(
            "SELECT m.* FROM messages m WHERE m.account_id=? AND m.kind='group' AND m.peer_id=? "
            "AND m.recalled=0 AND m.id<=? AND (m.sent_at<? OR (m.sent_at=? AND m.id<=?)) "
            "AND EXISTS (SELECT 1 FROM message_segments s WHERE s.message_row_id=m.id "
            "AND s.type='at' AND CAST(json_extract(s.data_json,'$.qq') AS TEXT)=?) "
            "ORDER BY m.sent_at DESC,m.id DESC LIMIT ?",
            (job.account_id, job.group_id, incoming_row['id'], incoming.sent_at, incoming.sent_at,
             incoming_row['id'], job.account_id, MENTION_LIMIT)) if job.kind == "group" else []
        recent_snapshot = tuple(self._snapshot_message(row, "recent", cutoff) for row in reversed(recent_rows))
        participants = sorted({str(row['sender_id']) for row in recent_rows} | {incoming.sender_id})
        groups = cognition_groups(self.archive, job.account_id) if job.kind == 'group' else None
        if groups is not None and (ambient_recall or job.trigger != 'mention'):
            # 自主语境严格隔离在当前群内，彻底杜绝他群记忆与他群语气词污染本群
            groups = frozenset({job.group_id})
        lexicon_hits: tuple[Object, ...] = ()
        if ambient_recall:
            library = TopicLibrary(self.state.cognition, self.archive)
            burst_msgs = [
                msg for msg in recent_snapshot
                if msg.sender_id != job.account_id and incoming.sent_at - msg.sent_at <= 300
            ][-4:] or [incoming]
            burst_texts = [
                (msg.reply_trigger or msg.text).strip()
                for msg in burst_msgs
                if (msg.reply_trigger or msg.text).strip()
            ]
            lexicon_hits = tuple(self.state.lexicon.match_texts(
                job.account_id,
                job.group_id if job.kind == 'group' else '',
                burst_texts,
                limit=4,
            ))
            lexicon_cues = [
                str(item.get('referent') or item.get('meaning') or '').strip()[:40]
                for item in lexicon_hits
            ]
            query_text = ' '.join([*(txt[:160] for txt in burst_texts), *(c for c in lexicon_cues if c)])
            burst_ids = {msg.message_id for msg in burst_msgs}
            earlier = [msg for msg in recent_snapshot if msg.message_id not in burst_ids]
            recent_text = ' '.join((msg.reply_trigger or msg.text).strip()[:120]
                                   for msg in reversed(earlier) if (msg.reply_trigger or msg.text).strip())
            anchors = tuple(dict.fromkeys(
                mid for msg in burst_msgs for mid in (msg.message_id, *(q.message_id for q in msg.quoted_messages))
            ))
            scope = (job.account_id, job.kind, job.group_id)
            knowledge, refs = library.recall(RecallQuery(
                scope, query_text, recent_text, tuple(participants), anchors,
                cutoff, incoming.sent_at, groups, memory_limit if memory_limit is not None else 8))
            recent_ids = {msg.message_id for msg in recent_snapshot} | {incoming.message_id}
            useful = [row for message_id in dict.fromkeys(str(ref['message_id']) for ref in refs)
                      if message_id not in recent_ids
                      and (row := self._message(job, message_id)) is not None and row['id'] != cutoff][:USEFUL_LIMIT]
            non_bot = [p for p in participants if p != job.account_id]
            if non_bot:
                extra_profiles = library.recall_profiles(scope, non_bot, cutoff, incoming.sent_at, limit=8)
                merged = list(objects(knowledge.get('participant_profiles', [])))
                seen_ids = {str(item.get('memory_id', '')) for item in merged}
                for item in extra_profiles:
                    mid = str(item.get('memory_id', ''))
                    if mid not in seen_ids:
                        merged.append(item)
                        seen_ids.add(mid)
                knowledge = {**knowledge, 'participant_profiles': merged}
        elif memory_limit is None:
            useful = self._useful_rows(job, participants, groups, incoming_row)
            knowledge = self.state.cognition.recall(job.account_id, participants, job.kind, job.group_id,
                                                    group_ids=groups)
        else:
            recent = ' '.join(str(row['text'])[:160] for row in recent_rows[1:])
            knowledge, refs = TopicLibrary(self.state.cognition, self.archive).recall(RecallQuery(
                (job.account_id, job.kind, job.group_id), incoming.reply_trigger or '', recent,
                tuple(participants), (incoming.message_id, *(q.message_id for q in incoming.quoted_messages)),
                cutoff, incoming.sent_at, groups, memory_limit))
            useful = [row for message_id in dict.fromkeys(str(ref['message_id']) for ref in refs)
                      if (row := self._message(job, message_id)) is not None and row['id'] != cutoff][:USEFUL_LIMIT]
        return BotContext(job.account_id, job.group_id, incoming, recent_snapshot,
                          tuple(self._snapshot_message(row, "mention", cutoff) for row in reversed(mention_rows)),
                          tuple(self._snapshot_message(row, "useful", cutoff) for row in useful),
                          tuple(str(row["phrase"]) for row in self.state.phrase_patterns(
                                self.learning_groups & groups if groups is not None else frozenset())),
                          job.kind, knowledge,
                          self._identity(job, incoming_row), job.trigger,
                          self.phrase_book.examples(job.account_id, job.group_id,
                                                    cutoff_id=cutoff - 1, cutoff_at=incoming.sent_at)
                          if job.kind == 'group' else (),
                          (),
                          lexicon_hits=lexicon_hits)

    def _snapshot_message(self, row: sqlite3.Row, reason: str, cutoff: int) -> ContextMessage:
        return self._context_message(row, (reason,), lambda quote_id: self._quoted_message(row, quote_id, cutoff))

    def _identity(self, job: BotJob, incoming: sqlite3.Row) -> BotIdentity:
        account = self.archive.db.execute("SELECT nickname FROM accounts WHERE account_id=?",
                                          (job.account_id,)).fetchone()
        if job.kind != 'group':
            return BotIdentity(job.account_id, str(account['nickname']) if account else '')
        group = self.archive.db.execute(
            "SELECT name FROM conversations WHERE account_id=? AND kind='group' AND peer_id=?",
            (job.account_id, job.group_id)).fetchone()
        card = self.archive.db.execute(
            "SELECT json_extract(raw_json,'$.sender.card') FROM messages "
            "WHERE account_id=? AND kind='group' AND peer_id=? AND sender_id=? AND recalled=0 "
            "AND id<=? AND (sent_at<? OR (sent_at=? AND id<?)) "
            "ORDER BY sent_at DESC,id DESC LIMIT 1",
            (job.account_id, job.group_id, job.account_id, incoming['id'], incoming['sent_at'],
             incoming['sent_at'], incoming['id'])).fetchone()
        return BotIdentity(job.account_id, str(account['nickname']) if account else '',
                           str(group['name']) if group else '',
                           str(card[0]) if card and isinstance(card[0], str) else '')

    def _quoted_message(self, row: sqlite3.Row, quote_id: str, cutoff: int) -> QuotedMessage | None:
        original = self.archive.db.execute(
            "SELECT sender_id,sender_name,text FROM messages WHERE account_id=? AND kind=? "
            "AND peer_id=? AND message_id=? AND recalled=0 AND id<=? "
            "AND (sent_at<? OR (sent_at=? AND id<?))",
            (row['account_id'], row['kind'], row['peer_id'], quote_id, cutoff,
             row['sent_at'], row['sent_at'], row['id'])).fetchone()
        if original is None:
            return None
        return QuotedMessage(quote_id, str(original['sender_id']), str(original['sender_name']),
                             str(original['text'])[:1000])

    def _mentions_bot(self, job: BotJob) -> bool:
        return self.archive.db.execute(
            "SELECT 1 FROM message_segments s JOIN messages m ON m.id=s.message_row_id "
            "WHERE m.account_id=? AND m.kind='group' AND m.peer_id=? AND m.message_id=? "
            "AND s.type='at' AND CAST(json_extract(s.data_json,'$.qq') AS TEXT)=? LIMIT 1",
            (job.account_id, job.group_id, job.message_id, job.account_id),
        ).fetchone() is not None

    def _message(self, job: BotJob, message_id: str) -> sqlite3.Row | None:
        return self.archive.db.execute(
            "SELECT * FROM messages WHERE account_id=? AND kind=? AND peer_id=? AND message_id=? AND recalled=0",
            (job.account_id, job.kind, job.group_id, message_id)).fetchone()

    def _rows(self, query: str, params: tuple[str | int, ...]) -> list[sqlite3.Row]:
        return list(self.archive.db.execute(query, params))

    def _useful_rows(self, job: BotJob, participants: list[str],
                     groups: frozenset[str] | None, incoming: sqlite3.Row) -> list[sqlite3.Row]:
        refs = self.state.cognition.selected_refs(job.account_id, participants, job.kind, job.group_id,
                                                 USEFUL_LIMIT, group_ids=groups)
        if groups is not None:
            refs.extend({'kind': 'group', 'peer_id': group_id, 'message_id': message_id}
                        for group_id, message_id in self.state.useful_refs(
                            job.account_id, self.learning_groups & groups, USEFUL_LIMIT))
        rows = []
        seen: set[tuple[str, str, str]] = set()
        for ref in refs:
            scope = (str(ref['kind']), str(ref['peer_id']), str(ref['message_id']))
            if scope in seen:
                continue
            seen.add(scope)
            row = self.archive.db.execute(
                "SELECT * FROM messages WHERE account_id=? AND kind=? AND peer_id=? AND message_id=? AND recalled=0",
                (job.account_id, *scope)).fetchone()
            if (row is not None and ((row['kind'], row['peer_id']) != (job.kind, job.group_id)
                    or (row['id'] <= incoming['id'] and row['sent_at'] <= incoming['sent_at']))):
                rows.append(row)
            if len(rows) == USEFUL_LIMIT:
                break
        return rows

    @staticmethod
    def _context_message(row: sqlite3.Row, reasons: tuple[str, ...],
                         quote: Callable[[str], QuotedMessage | None] | None = None) -> ContextMessage:
        raw = obj(loads(str(row["raw_json"])), "归档消息")
        rendered = []
        trigger = []
        quoted: list[QuotedMessage] = []
        account_id = str(row['account_id'])
        for part in segments(raw):
            kind = str(part.get("type", "unknown"))
            data = obj(part.get("data", {}), "消息段数据")
            text = ContextBuilder._segment_text(kind, data)
            rendered.append(text)
            if kind == 'reply':
                quote_id = data.get('id')
                if quote is not None and type(quote_id) in {int, str} and quote_id:
                    original = quote(str(quote_id))
                    if original is not None:
                        quoted.append(original)
            elif kind != 'at' or str(data.get('qq')) != account_id:
                trigger.append(text)
        return ContextMessage(str(row["peer_id"]), str(row["message_id"]), str(row["sender_id"]),
                              str(row["sender_name"]), int(row["sent_at"]),
                              "".join(rendered)[:2000], reasons, account_id, str(row['kind']),
                              tuple(quoted), "".join(trigger)[:2000])

    @staticmethod
    def _segment_text(kind: str, data: Object) -> str:
        if kind == "text":
            return str(data.get("text", ""))
        if kind == "at":
            return "@" + str(data.get("qq", "unknown"))
        if kind == "reply":
            return "[引用消息]"
        if kind == "image":
            summary = data.get("summary")
            if isinstance(summary, str):
                label = summary.strip()
                if 0 < len(label) <= 20:
                    return label
            return "[图片]"
        if kind in {"record", "video", "file"}:
            return {"record": "[语音]", "video": "[视频]", "file": "[文件]"}[kind]
        if kind in {"mface", "marketface"}:
            summary = data.get("summary")
            if isinstance(summary, str):
                label = summary.strip()
                if 0 < len(label) <= 20:
                    return label
            return "[表情]"
        if kind == "face":
            return "[表情]"
        if kind == "forward":
            return "[合并转发]"
        return f"[{kind}]"
