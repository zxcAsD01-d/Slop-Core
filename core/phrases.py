"""按当前群的可见文本提取短句、语境和来源。"""

import re
import sqlite3
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from database.bot_state import BotState
from database.jsonutil import ArchiveError, Json, Object, dumps, loads, objects
from database.store import Store

from .cache import cache_digest

PHRASE_WINDOW = 3000
PHRASE_TTL = 300
PHRASES_LIMIT = 16
MIN_MESSAGES = 4
MIN_AUTHORS = 3
PHRASE_CACHE_VERSION = 'phrases-snapshot-v2'
SHORT_TEXT = re.compile(r'[\u4e00-\u9fffA-Za-z]+[?？!！。~～…]*$')
UNSUITABLE = re.compile(r'傻[逼比]|操你|艹你|[死草]妈|他妈|你妈|傻狗|弱智|密码|电话|住址|账号|token', re.I)


@dataclass(frozen=True)
class Observation:
    message_id: str
    author: str
    previous: str
    situation: str


def short_phrase(raw: str) -> str:
    text = raw.strip().casefold()
    return text if 2 <= len(text) <= 12 and SHORT_TEXT.fullmatch(text) and not UNSUITABLE.search(text) else ''


def situation(previous: str) -> str:
    text = previous.strip()
    if not text:
        return '接图或其他非文本内容'
    if re.search(r'[?？]|[吗嘛么呢]$', text):
        return '接上文的提问'
    if re.search(r'^(好|行|可以|收到|没问题|确实)', text):
        return '接上文的确认或赞同'
    return '接上文的描述或评价'


class GroupPhraseBook:
    def __init__(self, archive: Store, state: BotState):
        self.archive, self.state = archive, state

    def examples(self, account: str, group: str, *, cutoff_id: int | None = None,
                 cutoff_at: int | None = None) -> tuple[Object, ...]:
        """旧调用读取最新窗口；指定边界时 ID 与时间须同时满足，均含边界。"""
        if any(value is not None and (type(value) is not int or value < 0)
               for value in (cutoff_id, cutoff_at)):
            raise ArchiveError('常用语截止边界必须为非负整数')
        rows = self._rows(account, group, cutoff_id, cutoff_at)
        watermark = cache_digest([PHRASE_CACHE_VERSION, account, group, cutoff_id, cutoff_at,
                                  [[int(row['id']), str(row['message_id']), str(row['sender_id']),
                                    str(row['text']), int(row['sent_at'])] for row in rows]])
        row = self.state.db.execute('SELECT built_at,examples_json FROM bot_group_phrase_cache '
                                    'WHERE account_id=? AND group_id=?', (account, group)).fetchone()
        now = int(time.time())
        if row is not None and 0 <= now - row['built_at'] < PHRASE_TTL:
            cached = loads(row['examples_json'])
            if (isinstance(cached, dict) and cached.get('version') == PHRASE_CACHE_VERSION
                    and cached.get('source_watermark') == watermark):
                return tuple(objects(cached.get('examples'), '常用语缓存用例'))
        found = self._learn(account, rows)
        snapshot: Object = {'version': PHRASE_CACHE_VERSION, 'source_watermark': watermark,
                            'cutoff_id': cutoff_id, 'cutoff_at': cutoff_at, 'examples': found}
        with self.state.db:
            self.state.db.execute('INSERT INTO bot_group_phrase_cache VALUES (?,?,?,?) '
                                  'ON CONFLICT(account_id,group_id) DO UPDATE SET '
                                  'built_at=excluded.built_at,examples_json=excluded.examples_json',
                                  (account, group, now, dumps(snapshot)))
        return tuple(found)

    def _rows(self, account: str, group: str, cutoff_id: int | None,
              cutoff_at: int | None) -> list[sqlite3.Row]:
        clauses = ["account_id=?", "kind='group'", "peer_id=?", "recalled=0"]
        params: list[Json] = [account, group]
        for column, value in (('id', cutoff_id), ('sent_at', cutoff_at)):
            if value is not None:
                clauses.append(f'{column}<=?')
                params.append(value)
        return list(self.archive.db.execute(
            'SELECT id,message_id,sender_id,text,sent_at FROM messages WHERE ' + ' AND '.join(clauses)
            + ' ORDER BY sent_at DESC,id DESC LIMIT ?', (*params, PHRASE_WINDOW)))

    @staticmethod
    def _learn(account: str, rows: Sequence[sqlite3.Row]) -> list[Object]:
        samples: dict[str, list[Observation]] = defaultdict(list)
        previous = None
        for row in reversed(rows):
            text = short_phrase(row['text']) if row['sender_id'] != account else ''
            if (text and previous is not None and previous['sender_id'] not in {account, row['sender_id']}
                    and 0 <= row['sent_at'] - previous['sent_at'] <= 75):
                samples[text].append(Observation(row['message_id'], row['sender_id'],
                                                 short_phrase(previous['text']), situation(previous['text'])))
            previous = row
        ranked = sorted(samples.items(), key=lambda item: (-len(item[1]), item[0]))
        eligible = {phrase for phrase, uses in ranked
                    if len(uses) >= MIN_MESSAGES and len({s.author for s in uses}) >= MIN_AUTHORS}
        return [GroupPhraseBook._record(phrase, uses, eligible)
                for phrase, uses in ranked if phrase in eligible][:PHRASES_LIMIT]

    @staticmethod
    def _record(phrase: str, uses: list[Observation], eligible: set[str]) -> Object:
        examples: list[Object] = []
        seen: set[tuple[str, str]] = set()
        for item in reversed(uses):
            cue = item.previous if item.previous in eligible and item.previous != phrase else ''
            signature = (item.situation, cue)
            if signature in seen:
                continue
            examples.append({'situation': item.situation, 'previous_phrase': cue, 'reply': phrase,
                             'source_message_id': item.message_id})
            seen.add(signature)
            if len(examples) == 3:
                break
        return {'phrase': phrase, 'frequency': len(uses), 'author_count': len({s.author for s in uses}),
                'examples': examples, 'approved_for_direct_send': False}
