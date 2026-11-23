"""机器人本机管理 API；所有会话都在服务端按当前归档账号校验。"""

import re
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from aiohttp import web

from database.hygiene import audit_polluted_memories, clean_polluted_memories
from database.jsonutil import ArchiveError, Object, loads, obj
from database.lexicon import format_prompt_lines
from database.policy import (
    can_ambient_group,
    can_proactive_group,
    can_receive_chat,
    can_send_group,
    cognition_groups,
    ensure_policy_tables,
    is_strict_receive,
    set_ambient_allowed_group,
    set_proactive_allowed_group,
    set_receive_chat,
    set_reply_allowed_group,
    set_strict_receive,
)
from database.settings import BotSettings
from database.store import Store
from database.topic_library import Scope, TopicLibrary

from .persona import AUTONOMOUS_REACTIONS

if TYPE_CHECKING:
    from database.bot_state import BotState

MANAGEMENT_HEADER = 'X-NapChat-Management'
MANAGEMENT_RESOURCES = frozenset({
    'settings', 'scopes', 'cards', 'card', 'groups', 'monitor', 'lexicon', 'hygiene', 'proactive',
})
MAX_MANAGEMENT_BODY = 16384
_REACTION_LABELS = {eid: label.split('，', 1)[0] for _, (eid, label) in AUTONOMOUS_REACTIONS.items()}


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


def _trace_summary(trace: Object) -> str:
    parts: list[str] = []
    outcome = str(trace.get('outcome', '')).strip()
    if outcome:
        parts.append(outcome)
    if 'join_prob' in trace:
        parts.append(f"join={trace['join_prob']}")
    if 'bad_prob' in trace:
        parts.append(f"bad={trace['bad_prob']}")
    if 'repeat_prob' in trace:
        parts.append(f"rep={trace['repeat_prob']}")
    lex_terms = trace.get('lexicon_terms')
    if isinstance(lex_terms, list) and lex_terms:
        parts.append('梗:' + '/'.join(str(t) for t in lex_terms[:3]))
    return ' · '.join(parts)


class BotManagement:
    def __init__(
        self,
        archive: Store,
        library: TopicLibrary,
        settings: BotSettings,
        account: str,
        configuration: Callable[[], Object],
        *,
        state: 'BotState | None' = None,
        proactive_preview: Callable[[str], Awaitable[Object]] | None = None,
    ):
        self.archive, self.library, self.settings = archive, library, settings
        self.account, self.configuration = account, configuration
        self.state = state
        self.proactive_preview = proactive_preview
        self._hygiene_cache: tuple[tuple[int, int, int, int, int], int] | None = None

    def _polluted_memory_count(self) -> int:
        cog_db = self.library.state.db
        arch_db = self.archive.db
        hidden_row = cog_db.execute('SELECT COUNT(*) FROM cognition_hidden_memories').fetchone()
        hidden_count = int(hidden_row[0]) if hidden_row else 0
        key = (
            int(cog_db.execute('PRAGMA data_version').fetchone()[0]),
            int(cog_db.total_changes),
            int(arch_db.execute('PRAGMA data_version').fetchone()[0]),
            int(arch_db.total_changes),
            hidden_count,
        )
        if self._hygiene_cache is not None and self._hygiene_cache[0] == key:
            return self._hygiene_cache[1]
        count = int(audit_polluted_memories(self.library.state, self.archive, self.account)['polluted_count'])
        self._hygiene_cache = (key, count)
        return count

    async def handle(self, request: web.Request) -> web.Response:
        resource = request.match_info['resource']
        if resource not in MANAGEMENT_RESOURCES:
            raise web.HTTPNotFound()
        try:
            if request.method == 'POST':
                payload = await self._body(request)
                if resource == 'proactive':
                    return web.json_response(await self._handle_proactive_post(payload))
                return web.json_response(self._write(request, resource, payload))
            return web.json_response(self._read(request, resource))
        except (ArchiveError, UnicodeError) as error:
            return web.json_response({'error': str(error)}, status=400)

    @staticmethod
    async def _body(request: web.Request) -> Object:
        if request.content_type != 'application/json':
            raise web.HTTPUnsupportedMediaType()
        size = request.content_length
        if size is None or not 0 < size <= MAX_MANAGEMENT_BODY:
            raise web.HTTPRequestEntityTooLarge(max_size=MAX_MANAGEMENT_BODY, actual_size=size or 0)
        return obj(loads((await request.read()).decode('utf-8')), '管理设置')

    def _read(self, request: web.Request, resource: str) -> Object:
        if resource == 'settings':
            return {'settings': self.settings.current().as_json(), 'config': self.configuration()}
        if resource == 'scopes':
            return {'scopes': self._scopes()}
        if resource == 'groups':
            return self._groups_data()
        if resource == 'monitor':
            return self._monitor_data(request)
        if resource == 'lexicon':
            return self._lexicon_read(request)
        if resource == 'hygiene':
            return self._hygiene_read()
        if resource == 'proactive':
            return self._proactive_read()
        scope = self._scope(request)
        page = self._page(request, 'page')
        if resource == 'cards':
            search = request.query.get('search', '').strip()
            if len(search) > 120:
                raise ArchiveError('搜索内容不能超过 120 字')
            return self.library.cards(scope, search, page)
        return self.library.detail(scope, self._topic(request), page, self._page(request, 'memory_page'))

    def _write(self, request: web.Request, resource: str, payload: Object) -> Object:
        if resource == 'settings':
            return {'settings': self.settings.update(payload).as_json()}
        if resource == 'groups':
            return self._handle_groups(payload)
        if resource == 'lexicon':
            return self._lexicon_write(payload)
        if resource == 'hygiene':
            self._hygiene_cache = None
            return self._hygiene_write(payload)
        if resource != 'card':
            raise web.HTTPMethodNotAllowed('POST', ['GET'])
        self._hygiene_cache = None
        self.library.update(self._scope(request), self._topic(request), payload)
        return {'ok': True}

    def _groups_data(self) -> Object:
        ensure_policy_tables(self.archive)
        convs = self.archive.db.execute(
            """SELECT c.kind, c.peer_id, c.name,
                      (SELECT COUNT(*) FROM messages m
                       WHERE m.account_id=c.account_id AND m.kind=c.kind AND m.peer_id=c.peer_id AND m.recalled=0) AS msg_count,
                      (SELECT MAX(m.sent_at) FROM messages m
                       WHERE m.account_id=c.account_id AND m.kind=c.kind AND m.peer_id=c.peer_id AND m.recalled=0) AS last_at
               FROM conversations c WHERE c.account_id=?
               ORDER BY c.kind, last_at DESC NULLS LAST, c.peer_id""",
            (self.account,),
        ).fetchall()
        config = self.configuration()
        lex_counts = self.state.lexicon.stats(self.account)['by_group'] if self.state is not None else {}
        items = []
        for c in convs:
            kind, peer_id, name = str(c['kind']), str(c['peer_id']), str(c['name'])
            monitored = (self.archive.is_target(self.account, kind, peer_id)
                         and can_receive_chat(self.archive, self.account, kind, peer_id))
            reply_allowed = (kind == 'group' and monitored
                             and can_send_group(self.archive, self.account, peer_id, 1))
            ambient_allowed = (kind == 'group' and monitored
                               and can_ambient_group(self.archive, self.account, peer_id))
            proactive_allowed = (kind == 'group' and reply_allowed
                                 and can_proactive_group(self.archive, self.account, peer_id, 1))
            items.append({
                'kind': kind,
                'peer_id': peer_id,
                'name': name or peer_id,
                'messages': int(c['msg_count'] or 0),
                'last_at': int(c['last_at'] or 0),
                'is_monitored': monitored,
                'is_reply_allowed': reply_allowed,
                'is_ambient_allowed': ambient_allowed,
                'is_proactive_allowed': proactive_allowed,
                'lexicon_count': int(lex_counts.get(peer_id, 0)) if kind == 'group' else 0,
            })
        return {
            'strict_receive': is_strict_receive(self.archive, self.account),
            'live_groups': config.get('live_groups', []),
            'proactive_groups': config.get('proactive_groups', []),
            'groups': items,
        }

    def _handle_groups(self, payload: Object) -> Object:
        ensure_policy_tables(self.archive)
        action = payload.get('action')
        if action == 'set_strict':
            enabled = bool(payload.get('enabled', True))
            if enabled:
                existing = self.archive.db.execute(
                    'SELECT kind, peer_id FROM targets WHERE account_id=?', (self.account,)
                ).fetchall()
                for row in existing:
                    k, p = str(row[0]), str(row[1])
                    if self.archive.db.execute(
                        'SELECT 1 FROM bot_group_policies WHERE account_id=? AND kind=? AND peer_id=?',
                        (self.account, k, p),
                    ).fetchone() is None:
                        set_receive_chat(self.archive, self.account, k, p, True)
            set_strict_receive(self.archive, self.account, enabled)
            return self._groups_data()
        peer_id = str(payload.get('peer_id', payload.get('group_id', '')))
        kind = str(payload.get('kind', 'group'))
        enabled = bool(payload.get('enabled', True))
        if not re.fullmatch(r'[0-9]{1,30}', peer_id):
            raise ArchiveError('会话编号无效')
        if action == 'set_monitor':
            set_receive_chat(self.archive, self.account, kind, peer_id, enabled)
            return self._groups_data()
        if kind != 'group':
            raise ArchiveError('仅群聊支持该机器人交互权限开关')
        if action == 'set_reply':
            set_reply_allowed_group(self.archive, self.account, peer_id, enabled)
            return self._groups_data()
        if action == 'set_ambient':
            set_ambient_allowed_group(self.archive, self.account, peer_id, enabled)
            return self._groups_data()
        if action == 'set_proactive':
            set_proactive_allowed_group(self.archive, self.account, peer_id, enabled)
            return self._groups_data()
        raise ArchiveError('未知的群组操作指令')

    def _monitor_data(self, request: web.Request | None = None) -> Object:
        group_filter = request.query.get('group_id', '').strip() if request is not None else ''
        if group_filter and not re.fullmatch(r'[0-9]{1,30}', group_filter):
            raise ArchiveError('群号过滤参数无效')

        msg_where = 'm.account_id=? AND m.recalled=0'
        msg_params: list[str] = [self.account]
        if group_filter:
            msg_where += " AND m.kind='group' AND m.peer_id=?"
            msg_params.append(group_filter)

        rows = self.archive.db.execute(
            f"""SELECT m.kind, m.peer_id, COALESCE(c.name, m.peer_id) AS peer_name,
                       m.sender_id, m.sender_name, m.text, m.sent_at, m.source
                FROM messages m
                JOIN targets t ON t.account_id=m.account_id AND t.kind=m.kind AND t.peer_id=m.peer_id
                LEFT JOIN conversations c ON c.account_id=m.account_id AND c.kind=m.kind AND c.peer_id=m.peer_id
                WHERE {msg_where}
                ORDER BY m.sent_at DESC, m.id DESC LIMIT 30""",
            msg_params,
        ).fetchall()
        messages = [
            {
                'kind': str(r['kind']),
                'peer_id': str(r['peer_id']),
                'peer_name': str(r['peer_name'] or r['peer_id']),
                'sender_id': str(r['sender_id']),
                'sender_name': str(r['sender_name'] or r['sender_id']),
                'text': str(r['text'])[:160],
                'sent_at': int(r['sent_at']),
                'source': str(r['source']),
                'is_reply_group': str(r['kind']) == 'group' and can_send_group(
                    self.archive, self.account, str(r['peer_id']), 1),
            }
            for r in rows
            if can_receive_chat(self.archive, self.account, str(r['kind']), str(r['peer_id']))
        ]
        jobs: list[Object] = []
        config = self.configuration()
        stats: Object = {
            'total_24h': 0,
            'sent_24h': 0,
            'react_24h': 0,
            'proactive_24h': 0,
            'ignored_24h': 0,
            'failed_24h': 0,
            'veto_quality_24h': 0,
            'avg_latency_ms': 0,
            'p50_latency_ms': 0,
            'p95_latency_ms': 0,
            'humanize_delay': bool(config.get('humanize_delay', True)),
            'lexicon_count': 0,
            'polluted_memory_count': 0,
        }
        if self.state is not None:
            conv_names = {
                str(r[0]): str(r[1])
                for r in self.archive.db.execute(
                    "SELECT peer_id, name FROM conversations WHERE account_id=? AND kind='group'",
                    (self.account,),
                ).fetchall()
            }
            job_where = 'j.account_id=?'
            job_params: list[str] = [self.account]
            if group_filter:
                job_where += ' AND j.group_id=?'
                job_params.append(group_filter)
            job_rows = self.state.db.execute(
                f"""SELECT j.group_id, j.sender_id, j.trigger, j.status, j.error, j.updated_at,
                           d.method, d.target_message_id, d.decision_json
                    FROM bot_jobs j
                    LEFT JOIN bot_decisions d ON d.event_key=j.event_key
                    WHERE {job_where}
                    ORDER BY j.updated_at DESC, j.rowid DESC LIMIT 25""",
                job_params,
            ).fetchall()
            for r in job_rows:
                reply_text = ''
                method = str(r['method'] or '')
                target_mid = str(r['target_message_id'] or '')
                latency_ms = 0
                trace_summary = ''
                lexicon_terms: list[str] = []
                if r['decision_json']:
                    try:
                        dec = obj(loads(str(r['decision_json'])))
                        payload = obj(dec.get('payload', {})) if isinstance(dec.get('payload'), dict) else {}
                        reply_text = str(dec.get('text') or payload.get('text', ''))[:120]
                        if not reply_text and method == 'reaction':
                            eid = str(payload.get('emoji_id', ''))
                            label = _REACTION_LABELS.get(eid, eid or '表情')
                            reply_text = f'表情回应({label}) #{target_mid}' if target_mid else f'表情回应({label})'
                        trace = payload.get('autonomous_trace')
                        if isinstance(trace, dict):
                            if isinstance(trace.get('latency_ms'), int):
                                latency_ms = int(trace['latency_ms'])
                            trace_summary = _trace_summary(trace)
                            raw_terms = trace.get('lexicon_terms')
                            if isinstance(raw_terms, list):
                                lexicon_terms = [str(t) for t in raw_terms[:4]]
                    except ArchiveError:
                        pass
                gid = str(r['group_id'])
                jobs.append({
                    'group_id': gid,
                    'group_name': conv_names.get(gid) or gid,
                    'sender_id': str(r['sender_id']),
                    'trigger': str(r['trigger']),
                    'status': str(r['status']),
                    'error': str(r['error'] or ''),
                    'method': method,
                    'target_message_id': target_mid,
                    'reply_text': reply_text,
                    'latency_ms': latency_ms,
                    'trace_summary': trace_summary,
                    'lexicon_terms': lexicon_terms,
                    'updated_at': int(r['updated_at']),
                })

            cutoff_24h = int(time.time()) - 86400
            agg_where = 'j.account_id=? AND j.updated_at>=?'
            agg_params: list[str | int] = [self.account, cutoff_24h]
            if group_filter:
                agg_where += ' AND j.group_id=?'
                agg_params.append(group_filter)
            agg_rows = self.state.db.execute(
                f"""SELECT j.trigger, j.status, d.method, d.decision_json
                    FROM bot_jobs j
                    LEFT JOIN bot_decisions d ON d.event_key=j.event_key
                    WHERE {agg_where}""",
                agg_params,
            ).fetchall()
            latencies: list[int] = []
            for r in agg_rows:
                stats['total_24h'] += 1
                st, trig, meth = str(r['status']), str(r['trigger']), str(r['method'] or '')
                if st in {'sent', 'dry_run'}:
                    if meth == 'reaction':
                        stats['react_24h'] += 1
                    else:
                        stats['sent_24h'] += 1
                    if trig == 'proactive':
                        stats['proactive_24h'] += 1
                elif st == 'ignored':
                    stats['ignored_24h'] += 1
                elif st in {'failed', 'uncertain'}:
                    stats['failed_24h'] += 1
                if r['decision_json']:
                    try:
                        dec = obj(loads(str(r['decision_json'])))
                        payload = dec.get('payload')
                        if isinstance(payload, dict) and isinstance(payload.get('autonomous_trace'), dict):
                            tr = payload['autonomous_trace']
                            if tr.get('outcome') == 'veto_semantic_quality':
                                stats['veto_quality_24h'] += 1
                            if isinstance(tr.get('latency_ms'), int) and tr['latency_ms'] > 0:
                                latencies.append(int(tr['latency_ms']))
                    except ArchiveError:
                        pass
            if latencies:
                stats['avg_latency_ms'] = int(sum(latencies) / len(latencies))
                stats['p50_latency_ms'] = _percentile(latencies, 0.50)
                stats['p95_latency_ms'] = _percentile(latencies, 0.95)
            stats['lexicon_count'] = self.state.lexicon.stats(self.account)['enabled']
            stats['polluted_memory_count'] = self._polluted_memory_count()
        return {
            'strict_receive': is_strict_receive(self.archive, self.account),
            'group_filter': group_filter,
            'messages': messages,
            'jobs': jobs,
            'stats': stats,
            'config': config,
        }

    def _require_state(self) -> 'BotState':
        if self.state is None:
            raise ArchiveError('未挂载机器人状态库，无法使用词库功能')
        return self.state

    def _lexicon_read(self, request: web.Request) -> Object:
        state = self._require_state()
        scope_mode = request.query.get('scope', 'all').strip()
        group_id_raw = request.query.get('group_id', '').strip()
        search = request.query.get('search', '').strip()
        if group_id_raw and not re.fullmatch(r'[0-9]{1,30}', group_id_raw):
            raise ArchiveError('词库筛选群号格式无效')
        if scope_mode == 'global':
            entries = state.lexicon.list_entries(self.account, group_id='', search=search)
        elif scope_mode == 'group' and group_id_raw:
            entries = state.lexicon.list_entries(
                self.account, group_id=group_id_raw, search=search, include_global=False,
            )
        elif group_id_raw:
            entries = state.lexicon.list_entries(
                self.account, group_id=group_id_raw, search=search, include_global=True,
            )
        else:
            entries = state.lexicon.list_entries(self.account, group_id=None, search=search)
        group_names = {
            str(r['peer_id']): str(r['name'] or r['peer_id'])
            for r in self.archive.db.execute(
                "SELECT peer_id, name FROM conversations WHERE account_id=? AND kind='group'",
                (self.account,),
            ).fetchall()
        }
        for item in entries:
            gid = str(item['group_id'])
            item['group_name'] = '全局通用' if not gid else group_names.get(gid, gid)
        return {
            'entries': entries,
            'stats': state.lexicon.stats(self.account),
            'groups': [
                {'group_id': gid, 'name': name}
                for gid, name in sorted(group_names.items(), key=lambda pair: pair[1])
            ],
        }

    def _lexicon_write(self, payload: Object) -> Object:
        state = self._require_state()
        action = str(payload.get('action', '')).strip()
        if action == 'upsert':
            raw_aliases = payload.get('aliases', [])
            if isinstance(raw_aliases, str):
                aliases = [part.strip() for part in re.split(r'[,，\n;；]+', raw_aliases) if part.strip()]
            elif isinstance(raw_aliases, list):
                aliases = [str(item) for item in raw_aliases if isinstance(item, str)]
            else:
                raise ArchiveError('词条别名格式无效')
            raw_id = payload.get('lexicon_id')
            if raw_id is not None and (type(raw_id) is not int or raw_id <= 0):
                raise ArchiveError('词条编号无效')
            raw_conf = payload.get('confidence', 90)
            entry = state.lexicon.upsert(
                self.account,
                lexicon_id=raw_id,
                group_id=str(payload.get('group_id', '')).strip(),
                term=str(payload.get('term', '')),
                aliases=aliases,
                referent=str(payload.get('referent', '')),
                meaning=str(payload.get('meaning', '')),
                usage_hint=str(payload.get('usage_hint', '')),
                source=str(payload.get('source', 'manual')),
                confidence=int(raw_conf) if isinstance(raw_conf, int) and not isinstance(raw_conf, bool) else 90,
                enabled=bool(payload.get('enabled', True)),
            )
            return {'entry': entry, 'stats': state.lexicon.stats(self.account)}
        if action == 'toggle':
            lex_id = payload.get('lexicon_id')
            if type(lex_id) is not int or lex_id <= 0:
                raise ArchiveError('词条编号无效')
            entry = state.lexicon.set_enabled(self.account, lex_id, bool(payload.get('enabled', True)))
            return {'entry': entry, 'stats': state.lexicon.stats(self.account)}
        if action == 'delete':
            lex_id = payload.get('lexicon_id')
            if type(lex_id) is not int or lex_id <= 0:
                raise ArchiveError('词条编号无效')
            state.lexicon.delete(self.account, lex_id)
            return {'ok': True, 'stats': state.lexicon.stats(self.account)}
        if action == 'test':
            gid = str(payload.get('group_id', '')).strip()
            if gid and not re.fullmatch(r'[0-9]{1,30}', gid):
                raise ArchiveError('测试群号无效')
            text = str(payload.get('text', ''))
            hits = state.lexicon.match_texts(self.account, gid, [text], limit=6, record_hits=False)
            return {'hits': hits, 'prompt_lines': format_prompt_lines(hits)}
        if action == 'mine':
            gid = str(payload.get('group_id', '')).strip()
            if not re.fullmatch(r'[0-9]{1,30}', gid):
                raise ArchiveError('挖掘候选项必须指定有效的群号')
            candidates = state.lexicon.mine_candidates(self.archive, self.account, gid, message_limit=400, top_k=15)
            return {'group_id': gid, 'candidates': candidates}
        raise ArchiveError('未知的词库操作指令')

    def _hygiene_read(self) -> Object:
        report = audit_polluted_memories(self.library.state, self.archive, self.account)
        return {k: v for k, v in report.items() if k != 'polluted_ids'}

    def _hygiene_write(self, payload: Object) -> Object:
        action = str(payload.get('action', 'clean')).strip()
        if action != 'clean':
            raise ArchiveError('未知的记忆净化操作')
        return clean_polluted_memories(
            self.library.state, self.archive, self.account, dry_run=bool(payload.get('dry_run', False)),
        )

    def _proactive_read(self) -> Object:
        from .autonomous import AutonomousProactiveInitiator

        ensure_policy_tables(self.archive)
        groups = self._groups_data()['groups']
        proactive_groups: list[Object] = []
        checker = AutonomousProactiveInitiator(None)
        if self.state is not None:
            for g in groups:
                if g['kind'] != 'group' or not (g['is_reply_allowed'] or g['is_proactive_allowed']):
                    continue
                gid = str(g['peer_id'])
                st = checker.status(self.archive, self.state, self.account, gid)
                proactive_groups.append({
                    **st,
                    'name': g['name'],
                    'is_proactive_allowed': g['is_proactive_allowed'],
                })
        recent_jobs: list[Object] = []
        if self.state is not None:
            rows = self.state.db.execute(
                "SELECT j.group_id, j.status, j.error, j.updated_at, d.decision_json "
                "FROM bot_jobs j LEFT JOIN bot_decisions d USING(event_key) "
                "WHERE j.account_id=? AND j.trigger='proactive' ORDER BY j.updated_at DESC LIMIT 10",
                (self.account,),
            ).fetchall()
            for r in rows:
                text = ''
                if r['decision_json']:
                    try:
                        text = str(obj(loads(str(r['decision_json']))).get('text', ''))[:120]
                    except ArchiveError:
                        pass
                recent_jobs.append({
                    'group_id': str(r['group_id']),
                    'status': str(r['status']),
                    'error': str(r['error'] or ''),
                    'text': text,
                    'updated_at': int(r['updated_at']),
                })
        return {'groups': proactive_groups, 'recent': recent_jobs}

    async def _handle_proactive_post(self, payload: Object) -> Object:
        action = str(payload.get('action', '')).strip()
        gid = str(payload.get('group_id', '')).strip()
        if action != 'preview' or not re.fullmatch(r'[0-9]{1,30}', gid):
            raise ArchiveError('主动话题预览参数无效')
        if not self.archive.is_target(self.account, 'group', gid):
            raise ArchiveError('目标群不在已归档会话中')
        if self.proactive_preview is None:
            raise ArchiveError('未启用模型，无法生成主动话题预览')
        return await self.proactive_preview(gid)

    def _scopes(self) -> list[Object]:
        groups = cognition_groups(self.archive, self.account)
        rows = self.archive.db.execute("""SELECT kind,peer_id,name FROM targets
            JOIN conversations USING(account_id,kind,peer_id) WHERE account_id=?
            ORDER BY kind,name,peer_id""", (self.account,))
        return [dict(row) for row in rows if row['kind'] == 'private' or row['peer_id'] in groups]

    def _scope(self, request: web.Request) -> Scope:
        kind, peer = request.query.get('kind', ''), request.query.get('peer_id', '')
        if (kind not in {'group', 'private'} or not re.fullmatch(r'[0-9]{1,30}', peer)
                or not self.archive.is_target(self.account, kind, peer)
                or (kind == 'group' and peer not in cognition_groups(self.archive, self.account))):
            raise web.HTTPNotFound(text='归档会话未授权')
        return self.account, kind, peer

    @staticmethod
    def _topic(request: web.Request) -> str:
        topic = request.query.get('topic_id', '')
        if not 1 <= len(topic) <= 240:
            raise ArchiveError('话题编号无效')
        return topic

    @staticmethod
    def _page(request: web.Request, key: str) -> int:
        page = request.query.get(key, '0')
        if not re.fullmatch(r'[0-9]{1,5}', page):
            raise ArchiveError('分页编号无效')
        return int(page)
