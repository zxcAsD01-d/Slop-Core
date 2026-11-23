"""识别群里对这套服务已确认发言的引用和紧接追问。"""

import re
import sqlite3
import time
from dataclasses import dataclass

from database.bot_state import BotJob, BotState
from database.jsonutil import loads, obj
from database.policy import can_send_group
from database.store import Store, segments

FRESH_SECONDS = 60
QUOTE_SECONDS = 300
FOLLOWUP_SECONDS = 60
COOLDOWN_SECONDS = 10
QUESTION_END = re.compile(r"[?？]|[吗嘛么呢][。！!…~～]*$")
NO_REPLY = re.compile(r"先不用回|不用回复|不用回我|不用接话|别回我|别回复|不要回复|不是(?:在)?(?:跟|对)你说")


@dataclass(frozen=True)
class Engagement:
    archive: Store
    state: BotState
    since: int
    allowed_groups: frozenset[str] | None = None

    def classify(self, job: BotJob) -> str:
        allowed_group = self.allowed_groups is None or job.group_id in self.allowed_groups
        if (job.kind != 'group' or not allowed_group or job.sender_id == job.account_id
                or not can_send_group(self.archive, job.account_id, job.group_id, self.since)):
            return ''
        row = self.archive.db.execute(
            "SELECT id,sent_at,raw_json FROM messages WHERE account_id=? AND kind='group' AND peer_id=? "
            "AND message_id=? AND sender_id=? AND recalled=0",
            (job.account_id, job.group_id, job.message_id, job.sender_id)).fetchone()
        now = int(time.time())
        if row is None or not max(self.since, now - FRESH_SECONDS) <= row['sent_at'] <= now + 5:
            return ''
        parts = segments(obj(loads(row['raw_json'])))
        if any(part['type'] == 'at' for part in parts):
            return ''
        text = ''.join(str(obj(part['data']).get('text', '')) for part in parts if part['type'] == 'text').strip()
        if not any(c.isalnum() for c in text) or NO_REPLY.search(text):
            return ''
        quotes = [str(obj(part['data']).get('id', '')) for part in parts if part['type'] == 'reply']
        if (not quotes and not QUESTION_END.search(text)) or self._cooldown(job, now):
            return ''
        if quotes:
            return 'quote_bot' if any(self._is_visible_quote(job, row, mid) for mid in quotes) else ''
        return 'followup' if self._followup(job, row) else ''

    def _is_visible_quote(self, job: BotJob, row: sqlite3.Row, mid: str) -> bool:
        return self._outbound(job, mid, row['sent_at'], QUOTE_SECONDS) is not None and self.archive.db.execute(
            "SELECT 1 FROM messages WHERE account_id=? AND kind='group' AND peer_id=? AND message_id=? "
            "AND sender_id=? AND recalled=0 AND (sent_at,id)<(?,?)",
            (job.account_id, job.group_id, mid, job.account_id, row['sent_at'], row['id'])).fetchone() is not None

    def _cooldown(self, job: BotJob, now: int) -> bool:
        return self.state.db.execute(
            "SELECT 1 FROM bot_jobs WHERE account_id=? AND group_id=? AND status='sent' "
            "AND trigger!='mention' AND updated_at>? LIMIT 1",
            (job.account_id, job.group_id, now - COOLDOWN_SECONDS)).fetchone() is not None

    def _outbound(self, job: BotJob, mid: str, sent_at: int, window: int) -> sqlite3.Row | None:
        if not mid:
            return None
        return self.state.db.execute(
            "SELECT sender_id,trigger FROM bot_jobs WHERE account_id=? AND group_id=? AND status='sent' "
            "AND reply_message_id=? AND updated_at BETWEEN ? AND ?",
            (job.account_id, job.group_id, mid, sent_at - window, sent_at + 5)).fetchone()

    def _followup(self, job: BotJob, row: sqlite3.Row) -> bool:
        previous = self.archive.db.execute(
            "SELECT message_id,sender_id FROM messages WHERE account_id=? AND kind='group' AND peer_id=? "
            "AND recalled=0 AND (sent_at,id)<(?,?) ORDER BY sent_at DESC,id DESC LIMIT 1",
            (job.account_id, job.group_id, row['sent_at'], row['id'])).fetchone()
        if previous is None or previous['sender_id'] != job.account_id:
            return False
        origin = self._outbound(job, previous['message_id'], row['sent_at'], FOLLOWUP_SECONDS)
        return origin is not None and origin['sender_id'] == job.sender_id and origin['trigger'] == 'mention'
