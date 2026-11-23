"""持久消息观察、查看门控与可恢复的串行话题/记忆管线。"""

import asyncio
import hashlib
import logging
import sqlite3
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from database.cognition_source import message_ref, scope_ref
from database.jsonutil import ArchiveError, Object, dumps, loads, obj, objects
from database.policy import can_preview_group, cognition_groups, learning_access
from database.store import Store, segments

from .attention import AttentionPolicy
from .cognition_models import CognitionModels
from .context import ContextBuilder

if TYPE_CHECKING:
    from database.bot_state import BotJob, BotState

LOGGER = logging.getLogger(__name__)
METADATA = """m.id AS row_id,m.account_id,m.kind,m.peer_id,m.message_id,m.sender_id,
    m.first_seen_at AS received_at,m.recalled,EXISTS(
      SELECT 1 FROM message_segments s WHERE s.message_row_id=m.id AND s.type='at'
      AND CAST(json_extract(s.data_json,'$.qq') AS TEXT)=m.account_id
    ) AS mentioned"""
RECONCILE_LIMIT = 500


def observe_message(archive: Store, state: 'BotState', account: str,
                    kind: str, peer: str, message_id: str) -> None:
    if kind == 'group' and peer not in cognition_groups(archive, account):
        return
    if not archive.is_target(account, kind, peer):
        return
    row = archive.db.execute(
        'SELECT ' + METADATA + ' FROM messages m WHERE m.account_id=? AND m.kind=? '
        'AND m.peer_id=? AND m.message_id=?', (account, kind, peer, message_id)).fetchone()
    if row is not None and not row['recalled']:
        _observe(state, row)


def _observe(state: 'BotState', row: sqlite3.Row) -> None:
    state.cognition.observe(str(row['account_id']), str(row['kind']), str(row['peer_id']),
                            str(row['message_id']), int(row['row_id']), str(row['sender_id']),
                            bool(row['mentioned']) and row['sender_id'] != row['account_id'],
                            int(row['received_at']))


class _CognitionYield(Exception):
    """收到待响应实时聊天消息时，在认知阶段间隙主动让出执行权。"""


class CognitionEngine:
    def __init__(self, archive: Store, state: 'BotState', models: CognitionModels | None,
                 policy: AttentionPolicy | None = None, *, seed_groups: frozenset[str] = frozenset(),
                 seed_snapshot_ids: frozenset[int] = frozenset(),
                 isolate_group_context: bool = False, include_context: bool = True):
        self.archive, self.state, self.models = archive, state, models
        self.policy = policy or AttentionPolicy()
        self.seed_groups = seed_groups
        self.seed_snapshot_ids = seed_snapshot_ids
        self.isolate_group_context = isolate_group_context
        self.include_context = include_context
        self.lock = asyncio.Lock()
        self.cleanup_at = 0

    def reconcile(self, access: dict[str, frozenset[str]] | None = None) -> None:
        """只补扫消息引用；归档成功但事件入队中断时也能恢复。"""
        self._reconcile_recalls()
        if access is None:
            access = learning_access(self.archive)
        cursor = self.state.cognition.get_meta('archive_watermark')
        if cursor is None:
            self._bootstrap(access)
            return
        self._bootstrap_learning(access)
        self._reconcile_new(int(cursor), access)

    def _reconcile_new(self, cursor: int, access: dict[str, frozenset[str]]) -> None:
        maximum = self._maximum()
        if maximum <= cursor:
            return
        rows = self.archive.db.execute(f"""SELECT {METADATA} FROM messages m
            JOIN targets t USING(account_id,kind,peer_id)
            WHERE m.id>? AND m.id<=? AND m.recalled=0
            ORDER BY m.id LIMIT ?""", (cursor, maximum, RECONCILE_LIMIT)).fetchall()
        for row in rows:
            scope = (str(row['account_id']), str(row['kind']), str(row['peer_id']))
            if self._allowed(scope, access):
                _observe(self.state, row)
        last_seen = int(rows[-1]['row_id']) if len(rows) == RECONCILE_LIMIT else maximum
        self.state.cognition.set_meta('archive_watermark', str(last_seen))

    def _reconcile_recalls(self) -> None:
        now = int(time.time())
        if now < self.cleanup_at:
            return
        since = int(self.state.cognition.get_meta('recall_watermark') or '0')
        rows = self.archive.db.execute(
            'SELECT account_id,kind,peer_id,message_id FROM messages '
            'WHERE recalled=1 AND updated_at>=?', (max(0, since - 1),)).fetchall()
        for row in rows:
            self.state.cognition.revoke(*(str(item) for item in row))
        self.state.cognition.set_meta('recall_watermark', str(now))
        self.cleanup_at = now + 5

    def _allowed(self, scope: tuple[str, str, str], access: dict[str, frozenset[str]]) -> bool:
        account, kind, peer = scope
        return (kind == 'private' or peer in access.get(account, ()) or peer in self.seed_groups) and (
            self.archive.is_target(*scope))

    async def process_seed_rows(self, scope: tuple[str, str, str], row_ids: list[int],
                                now: int | None = None) -> bool:
        """处理指定群的固定历史快照批次，不经过实时查看门控。"""
        self._validate_seed_rows(scope, row_ids)
        async with self.lock:
            if not self._allowed(scope, learning_access(self.archive)):
                raise ArchiveError('冷启动群未纳入接收范围')
            rows = self._seed_rows(scope, row_ids)
            pending_ids = self._observe_seed_rows(scope, rows)
            if not self._activate_seed_batch(scope, row_ids, pending_ids):
                return False
            await self._process(scope, int(time.time()) if now is None else now)
            return True

    def _validate_seed_rows(self, scope: tuple[str, str, str], row_ids: list[int]) -> None:
        if scope[1] != 'group' or scope[2] not in self.seed_groups:
            raise ArchiveError('冷启动分析范围无效')
        if not row_ids or len(row_ids) > self.policy.batch_limit or len(row_ids) != len(set(row_ids)):
            raise ArchiveError('冷启动批次条数或消息引用无效')
        if self.seed_snapshot_ids and not set(row_ids) <= self.seed_snapshot_ids:
            raise ArchiveError('冷启动批次超出固定快照')

    def _seed_rows(self, scope: tuple[str, str, str], row_ids: list[int]) -> list[sqlite3.Row]:
        placeholders = ','.join('?' for _ in row_ids)
        rows = self.archive.db.execute(
            f'SELECT * FROM messages WHERE account_id=? AND kind=? AND peer_id=? '
            f'AND id IN ({placeholders}) ORDER BY sent_at,id', (*scope, *row_ids)).fetchall()
        if len(rows) != len(row_ids):
            raise ArchiveError('冷启动快照包含缺失或跨群消息')
        return rows

    def _observe_seed_rows(self, scope: tuple[str, str, str],
                           rows: list[sqlite3.Row]) -> list[int]:
        pending_ids: list[int] = []
        for row in rows:
            message_id, row_id = str(row['message_id']), int(row['id'])
            if row['recalled']:
                self.state.cognition.revoke(*scope, message_id)
                continue
            current = self.state.db.execute(
                'SELECT status,revoked FROM cognition_pending WHERE account_id=? AND kind=? '
                'AND peer_id=? AND message_id=?', (*scope, message_id)).fetchone()
            if current is None:
                self.state.cognition.observe(*scope, message_id, row_id, str(row['sender_id']),
                                              False, int(row['first_seen_at']))
                current = self.state.db.execute(
                    'SELECT status,revoked FROM cognition_pending WHERE account_id=? AND kind=? '
                    'AND peer_id=? AND message_id=?', (*scope, message_id)).fetchone()
            if current is not None and current['status'] == 'pending' and not current['revoked']:
                pending_ids.append(row_id)
        return pending_ids

    def _activate_seed_batch(self, scope: tuple[str, str, str], row_ids: list[int],
                             pending_ids: list[int]) -> bool:
        key = 'active_batch:' + scope_ref(*scope)
        active = self.state.cognition.get_meta(key)
        if not pending_ids:
            self._clear_finished_seed_batch(scope, row_ids, key, active)
            return False
        encoded = dumps({'row_ids': pending_ids})
        if active and active != encoded:
            saved_ids = self._saved_seed_ids(active)
            if not self.seed_snapshot_ids or not set(saved_ids) <= self.seed_snapshot_ids:
                raise ArchiveError('存在其他未完成的认知批次')
            if not (set(saved_ids) <= set(row_ids) or set(row_ids) <= set(saved_ids)):
                raise ArchiveError('冷启动恢复批次与当前分片不相邻')
            batch = self.state.cognition.batch(*scope, saved_ids)
            self.state.cognition.reset_batch(str(batch['batch_id']))
        self.state.cognition.set_meta(key, encoded)
        return True

    def _clear_finished_seed_batch(self, scope: tuple[str, str, str], row_ids: list[int],
                                   key: str, active: str | None) -> None:
        if not active:
            return
        saved_ids = self._saved_seed_ids(active)
        allowed = self.seed_snapshot_ids or frozenset(row_ids)
        if not set(saved_ids) <= allowed:
            raise ArchiveError('存在其他未完成的认知批次')
        for saved_id in saved_ids:
            status = self.state.db.execute(
                'SELECT status,revoked FROM cognition_pending WHERE account_id=? AND kind=? '
                'AND peer_id=? AND row_id=?', (*scope, saved_id)).fetchone()
            if status is not None and status['status'] == 'pending' and not status['revoked']:
                raise ArchiveError('冷启动恢复批次仍包含待处理消息')
        self.state.cognition.set_meta(key, '')

    @staticmethod
    def _saved_seed_ids(active: str) -> list[int]:
        saved = obj(loads(active), '冷启动恢复批次')
        row_ids = saved.get('row_ids')
        if (not isinstance(row_ids, list) or not row_ids
                or any(type(value) is not int for value in row_ids)
                or len(row_ids) != len(set(row_ids))):
            raise ArchiveError('冷启动恢复批次引用损坏')
        return row_ids

    def _maximum(self) -> int:
        return int(self.archive.db.execute('SELECT COALESCE(MAX(id),0) FROM messages').fetchone()[0])

    def _bootstrap(self, access: dict[str, frozenset[str]]) -> None:
        maximum = self._maximum()
        for account, kind, peer in self.archive.db.execute('SELECT account_id,kind,peer_id FROM targets'):
            if kind == 'private':
                self._bootstrap_scope((account, kind, peer), maximum)
        self._bootstrap_learning(access, maximum)
        self.state.cognition.set_meta('archive_watermark', str(maximum))

    def _bootstrap_learning(self, access: dict[str, frozenset[str]], maximum: int | None = None) -> None:
        for account, groups in access.items():
            for group in sorted(groups):
                scope = (account, 'group', group)
                key = 'learning_bootstrap:' + scope_ref(*scope)
                if self.state.cognition.get_meta(key) is None:
                    if maximum is None:
                        maximum = self._maximum()
                    self._bootstrap_scope(scope, maximum)
                    self.state.cognition.set_meta(key, str(maximum))

    def _bootstrap_scope(self, scope: tuple[str, str, str], maximum: int) -> None:
        rows = self.archive.db.execute(
            'SELECT ' + METADATA + ' FROM messages m WHERE m.account_id=? AND m.kind=? '
            'AND m.peer_id=? AND m.recalled=0 AND m.id<=? '
            'ORDER BY m.sent_at DESC,m.id DESC LIMIT ?',
            (*scope, maximum, self.policy.batch_limit)).fetchall()
        for row in reversed(rows):
            _observe(self.state, row)

    async def tick(self, now: int | None = None, *,
                   should_yield: Callable[[], bool] | None = None) -> bool:
        """每次最多处理一个会话；同一把锁覆盖三个推理阶段，并在阶段间隙为实时回复让行。"""
        async with self.lock:
            access = learning_access(self.archive)
            self.reconcile(access)
            if self.models is None:
                return False
            now = int(time.time()) if now is None else now
            for snapshot in self.state.cognition.streams(
                    now, default_groups=frozenset(), learning_access=access):
                scope = self._scope(snapshot)
                if not self._allowed(scope, access) or self._has_active_cold_start(scope):
                    continue
                decision = self.policy.decide(snapshot, now)
                active_key = 'active_batch:' + scope_ref(*scope)
                has_active_batch = bool(self.state.cognition.get_meta(active_key))
                if has_active_batch and not decision.read:
                    decision = type(decision)(True, 'resume_batch')
                if not decision.read and not has_active_batch and decision.reason == 'model_check':
                    if not self._should_record(snapshot, now):
                        continue
                    if should_yield is not None and should_yield():
                        return False
                    try:
                        result = await asyncio.to_thread(
                            self.models.attend, self._attention_context(snapshot))
                        decision = type(decision)(bool(result['read']), str(result['reason']))
                    except Exception as error:
                        self.state.cognition.fail(*scope, type(error).__name__, now)
                        LOGGER.exception('消息查看门控失败，未读取新消息正文：%s',
                                         type(error).__name__)
                        return True
                if self._should_record(snapshot, now):
                    self.state.cognition.record_check(*scope, int(snapshot['pending_count']),
                                                      decision.read, decision.reason, now)
                if not decision.read:
                    continue
                try:
                    await self._process(scope, now, should_yield=should_yield)
                except _CognitionYield:
                    return False
                except Exception as error:
                    self.state.cognition.fail(*scope, type(error).__name__, now)
                    LOGGER.exception('话题/记忆分析失败，已保留待处理引用：%s', type(error).__name__)
                return True
            return False

    @staticmethod
    def _scope(snapshot: Object) -> tuple[str, str, str]:
        return str(snapshot['account_id']), str(snapshot['kind']), str(snapshot['peer_id'])

    def _has_active_cold_start(self, scope: tuple[str, str, str]) -> bool:
        """冷启动服务正在分析该群时让路，避免双进程争抢同一群的本地模型资源。"""
        if scope[1] != 'group':
            return False
        try:
            row = self.archive.db.execute(
                "SELECT 1 FROM cold_start_jobs WHERE account_id=? AND group_id=? AND status!='completed' LIMIT 1",
                (scope[0], scope[2]),
            ).fetchone()
        except sqlite3.OperationalError:
            return False
        return row is not None

    @staticmethod
    def _should_record(snapshot: Object, now: int) -> bool:
        return now - int(snapshot.get('last_checked_at', 0)) >= 10

    def _attention_context(self, snapshot: Object) -> Object:
        scope = self._scope(snapshot)
        pending = self.state.cognition.pending(*scope, limit=1)
        first_row = int(pending[0]['row_id']) if pending else 0
        processed = self.state.db.execute(
            "SELECT message_id FROM cognition_pending WHERE account_id=? AND kind=? AND peer_id=? "
            "AND status='processed' AND revoked=0 AND row_id<? ORDER BY row_id DESC LIMIT 5",
            (*scope, first_row)).fetchall()
        prior_ids = [str(row['message_id']) for row in processed]
        prior: list[Object] = []
        if prior_ids:
            placeholders = ','.join('?' for _ in prior_ids)
            rows = self.archive.db.execute(
                f'SELECT * FROM messages WHERE account_id=? AND kind=? AND peer_id=? '
                f'AND message_id IN ({placeholders}) AND recalled=0 ORDER BY sent_at,id',
                (*scope, *prior_ids)).fetchall()
        else:
            rows = []
        for row in rows:
            prior.append(self._message(scope, row))
        return {
            'scope': {'account_id': scope[0], 'kind': scope[1], 'peer_id': scope[2]},
            'batch_id': 'attention:' + hashlib.sha256(dumps(
                [*scope, int(snapshot['pending_count']), int(snapshot['oldest_at']),
                 int(snapshot['last_at'])]).encode()).hexdigest(),
            'pending_count': int(snapshot['pending_count']),
            'oldest_at': int(snapshot['oldest_at']), 'last_at': int(snapshot['last_at']),
            'mentioned': bool(snapshot['mentioned']),
            'last_read_at': int(snapshot['last_read_at']),
            'recent_checks': snapshot['recent_checks'],
            'recent_read_messages': prior}

    def ready(self, job: 'BotJob', *, realtime: bool = False) -> bool:
        if self.models is None:
            return True
        row = self.state.db.execute(
            "SELECT mentioned,received_at,revoked FROM cognition_pending "
            "WHERE account_id=? AND kind=? AND peer_id=? AND message_id=? AND status='pending'",
            (job.account_id, job.kind, job.group_id, job.message_id)).fetchone()
        if row is None:
            return True
        if not (realtime and job.kind == 'group' and can_preview_group(self.archive, job.account_id, job.group_id)):
            return False
        if row['revoked']:
            return True  # 交给归档检查结束任务，避免撤回消息占住队列。
        if not row['mentioned'] and job.trigger == 'mention':
            return False
        # 明确 @ 已满足查看门控，完成话题与记忆写入留给后台批次。
        return self.policy.decide({'pending_count': 1, 'mentioned': True,
                                   'oldest_at': int(row['received_at'])}, int(time.time())).read

    def _batch_rows(self, scope: tuple[str, str, str]) -> list[int]:
        key = 'active_batch:' + scope_ref(*scope)
        active = self.state.cognition.get_meta(key)
        if active:
            value = obj(loads(active), '恢复批次')
            rows = value.get('row_ids')
            if not isinstance(rows, list) or not rows or any(type(item) is not int for item in rows):
                raise ArchiveError('认知恢复批次的消息引用损坏')
            return [int(item) for item in rows]
        pending = self.state.cognition.pending(*scope, limit=self.policy.batch_limit)
        rows = [int(item['row_id']) for item in pending]
        if rows:
            self.state.cognition.set_meta(key, dumps({'row_ids': rows}))
        return rows

    async def _process(self, scope: tuple[str, str, str], now: int, *,
                       should_yield: Callable[[], bool] | None = None) -> None:
        row_ids = self._batch_rows(scope)
        if not row_ids:
            return
        batch = self.state.cognition.batch(*scope, row_ids)
        batch_id = str(batch['batch_id'])
        messages, pending_refs = self._messages(scope, row_ids)
        batch = self._snapshot(scope, row_ids, batch, messages)
        topics: list[Object] = []
        selections: list[Object] = []
        memories: list[Object] = []
        if pending_refs:
            topics, selections, memories = await self._analyze(scope, batch, messages, pending_refs,
                                                               should_yield=should_yield)
        if not self._still_current(scope, messages):
            self.state.cognition.reset_batch(batch_id)
            raise ArchiveError('分析期间原文已撤回，待重新分析有效消息')
        self.state.cognition.finish(batch_id, *scope, row_ids, topics, selections, memories, now)
        self.state.cognition.set_meta('active_batch:' + scope_ref(*scope), '')

    def _snapshot(self, scope: tuple[str, str, str], row_ids: list[int],
                  batch: Object, messages: list[Object]) -> Object:
        signature = hashlib.sha256(dumps(messages).encode()).hexdigest()
        key = 'source_snapshot:' + str(batch['batch_id'])
        previous = self.state.cognition.get_meta(key)
        if previous is not None and previous != signature:
            self.state.cognition.reset_batch(str(batch['batch_id']))
            batch = self.state.cognition.batch(*scope, row_ids)
        self.state.cognition.set_meta(key, signature)
        return batch

    def _messages(self, scope: tuple[str, str, str], row_ids: list[int]) -> tuple[list[Object], list[str]]:
        placeholders = ','.join('?' for _ in row_ids)
        rows = self.archive.db.execute(
            f'SELECT * FROM messages WHERE account_id=? AND kind=? AND peer_id=? '
            f'AND id IN ({placeholders}) AND recalled=0 ORDER BY sent_at,id',
            (*scope, *row_ids)).fetchall()
        if not rows:
            return [], []
        first = rows[0]
        previous: list[sqlite3.Row] = []
        if self.include_context:
            seed_scope = scope[1] == 'group' and scope[2] in self.seed_groups
            snapshot_ids = sorted(self.seed_snapshot_ids) if seed_scope else []
            snapshot_filter = ''
            snapshot_args: tuple[str | int, ...] = ()
            if seed_scope:
                if snapshot_ids:
                    snapshot_filter = 'AND id IN (SELECT CAST(value AS INTEGER) FROM json_each(?)) '
                    snapshot_args = (dumps(snapshot_ids),)
                else:
                    snapshot_filter = 'AND 1=0 '
            previous = self.archive.db.execute(
                'SELECT * FROM messages WHERE account_id=? AND kind=? AND peer_id=? AND recalled=0 '
                + snapshot_filter + 'AND (sent_at<? OR (sent_at=? AND id<?)) '
                'ORDER BY sent_at DESC,id DESC LIMIT 5',
                (*scope, *snapshot_args, first['sent_at'], first['sent_at'], first['id'])
            ).fetchall()
            if seed_scope and snapshot_ids:
                previous = [row for row in previous if int(row['id']) in self.seed_snapshot_ids]
            if not seed_scope:
                for row in previous:
                    self.state.cognition.observe_context(*scope, str(row['message_id']), int(row['id']),
                                                         str(row['sender_id']), int(row['first_seen_at']))
        combined = {int(row['id']): row for row in [*reversed(previous), *rows]}
        messages = [self._message(scope, row) for row in sorted(
            combined.values(), key=lambda row: (int(row['sent_at']), int(row['id'])))]
        refs = [message_ref(*scope, str(row['message_id'])) for row in rows]
        return messages, refs

    @staticmethod
    def _message(scope: tuple[str, str, str], row: sqlite3.Row) -> Object:
        result = ContextBuilder._context_message(row, ('topic_analysis',)).as_json()
        raw = obj(loads(str(row['raw_json'])), '认知原始消息')
        result['text'] = ''.join(ContextBuilder._segment_text(
            str(part.get('type', '')), obj(part.get('data', {}), '认知消息段')) for part in segments(raw))
        result.update(source_ref=message_ref(*scope, str(row['message_id'])),
                      row_id=int(row['id']), account_id=scope[0], kind=scope[1], peer_id=scope[2])
        return result

    def _still_current(self, scope: tuple[str, str, str], messages: list[Object]) -> bool:
        for message in messages:
            row = self.archive.db.execute(
                'SELECT recalled FROM messages WHERE account_id=? AND kind=? AND peer_id=? AND id=?',
                (*scope, message['row_id'])).fetchone()
            if row is None or row['recalled']:
                return False
        return True

    async def _stage(self, batch: Object, stage: str, context: Object, visibility: str = '') -> Object:
        saved = batch.get(stage + '_result')
        if isinstance(saved, dict) and (not visibility or saved.get('visibility') == visibility):
            return saved
        if self.models is None:
            raise ArchiveError('认知模型未配置')
        actions = {'topic': self.models.recognize, 'selection': self.models.select,
                   'memory': self.models.remember}
        result = await asyncio.to_thread(actions[stage], {**context, 'model_task': stage})
        stored = {**result, 'visibility': visibility} if visibility else result
        self.state.cognition.save_stage(str(batch['batch_id']), stage, stored)
        return result

    async def _analyze(self, scope: tuple[str, str, str], batch: Object, messages: list[Object],
                       pending_refs: list[str], *,
                       should_yield: Callable[[], bool] | None = None) -> tuple[list[Object], list[Object], list[Object]]:
        context: Object = {'scope': {'account_id': scope[0], 'kind': scope[1], 'peer_id': scope[2]},
                           'batch_id': batch['batch_id'], 'messages': messages,
                           'known_topics': self.state.cognition.topics(*scope),
                           'pending_source_refs': pending_refs}
        if should_yield is not None and should_yield():
            raise _CognitionYield()
        named = await self._stage(batch, 'topic', context)
        topics = self._named_topics(scope, str(batch['batch_id']), named)
        context['topics'] = topics
        if should_yield is not None and should_yield():
            raise _CognitionYield()
        selected = await self._stage(batch, 'selection', context)
        selections = [item for item in self._selections(selected, messages) if not self.state.cognition._excluded(
            scope, str(item['topic_id']), str(item['message_id']))]
        by_ref = {str(item['source_ref']): item for item in messages}
        selected_refs = {str(item['source_ref']) for item in selections}
        participants = sorted({str(by_ref[ref]['sender_id']) for ref in selected_refs})
        groups = cognition_groups(self.archive, scope[0]) if scope[1] == 'group' else None
        if groups is not None and self.isolate_group_context:
            groups = frozenset({scope[2]})
        visibility = dumps(sorted(groups)) if groups is not None else ''
        memory_context: Object = {**context, 'messages': [item for item in messages
                                                        if item['source_ref'] in selected_refs],
                                  'history_context': [{'speaker': str(item.get('sender_name') or
                                                                       item['sender_id']),
                                                       'text': str(item['text'])[:240]}
                                                      for item in messages
                                                      if item['source_ref'] not in pending_refs][-4:],
                                  'selections': selections, 'existing_memory':
                                  self.state.cognition.recall(scope[0], participants, scope[1], scope[2],
                                                              group_ids=groups)}
        if selections and should_yield is not None and should_yield():
            raise _CognitionYield()
        remembered = (await self._stage(batch, 'memory', memory_context, visibility)
                      if selections else {'entries': []})
        memories = self._memories(remembered, by_ref)
        selected_topics = {str(item['topic_id']) for item in selections}
        return [topic for topic in topics if topic['topic_id'] in selected_topics], selections, memories

    @staticmethod
    def _named_topics(scope: tuple[str, str, str], batch_id: str, result: Object) -> list[Object]:
        topics = objects(result.get('topics'), '话题列表')
        named = []
        for topic in topics:
            topic_id = str(topic['topic_id'])
            if topic_id.startswith('new:'):
                digest = hashlib.sha256((batch_id + ':' + topic_id).encode()).hexdigest()[:24]
                topic_id = scope_ref(*scope) + ':topic:' + digest
            named.append({**topic, 'topic_id': topic_id})
        return named

    @staticmethod
    def _selections(result: Object, messages: list[Object]) -> list[Object]:
        by_ref = {str(item['source_ref']): item for item in messages}
        selections = []
        for selection in objects(result.get('selections'), '话题原文选择'):
            source = by_ref[str(selection['source_ref'])]
            selections.append({**selection, 'message_id': source['message_id'],
                               'row_id': source['row_id'], 'sender_id': source['sender_id']})
        return selections

    @staticmethod
    def _memories(result: Object, by_ref: dict[str, Object]) -> list[Object]:
        entries = []
        for entry in objects(result.get('entries'), '记忆条目'):
            evidence = []
            refs = entry.get('evidence_refs', [])
            if not isinstance(refs, list):
                raise ArchiveError('记忆证据必须为数组')
            for ref in refs:
                source = by_ref[str(ref)]
                evidence.append({key: source[key] for key in
                                 ('source_ref', 'message_id', 'row_id', 'sender_id')})
            entries.append({**entry, 'evidence': evidence})
        return entries
