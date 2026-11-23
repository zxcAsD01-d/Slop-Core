"""机器人核心引擎、配置校验、快速候选、自主引擎与 CLI 端到端测试。"""

from __future__ import annotations

import asyncio
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from core.autonomous import (
    AmbientDebouncer,
    AutonomousDecisionModel,
    AutonomousReplyModel,
)
from core.cli import main as cli_main
from core.cognition_models import CognitionModels, _parse
from core.config import Config
from core.context import BotContext, ContextMessage
from core.events import event_authorized, ingest
from core.pipeline import (
    AntiDetectionGuard,
    BotDecision,
    BotPipeline,
    RegistryDecisionModel,
)
from core.quick_candidates import quick_candidates, resolve_candidate
from core.quick_candidates_cli import parser as quick_parser
from core.quick_candidates_cli import run as quick_run
from core.quick_reply import reply_from_candidate
from core.selector import route_candidates
from database import BotJob, BotState, Store
from database.jsonutil import ArchiveError
from database.policy import set_receive_chat, set_reply_allowed_group

ACCOUNT = "10000"
GROUP_A = "100001"
USER_A = "20001"


def make_mention_event(mid: int, text: str, *, sent_at: int | None = None, at_bot: bool = True) -> dict:
    parts: list[dict] = []
    if at_bot:
        parts.append({"type": "at", "data": {"qq": ACCOUNT}})
    parts.append({"type": "text", "data": {"text": text}})
    return {
        "post_type": "message",
        "message_type": "group",
        "self_id": int(ACCOUNT),
        "group_id": int(GROUP_A),
        "user_id": int(USER_A),
        "message_id": mid,
        "real_seq": mid,
        "time": int(time.time()) if sent_at is None else sent_at,
        "raw_message": text,
        "message": parts,
        "sender": {"user_id": int(USER_A), "nickname": "测试群友"},
    }


class FakeSender:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, BotDecision]] = []

    async def send(self, account_id: str, group_id: str, decision: BotDecision) -> str:
        self.sent.append((account_id, group_id, decision))
        return str(9000 + len(self.sent))


class FakeModel:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def complete(self, system_prompt: str, context: dict) -> str:
        self.calls.append((system_prompt, context))
        return self._responses.pop(0)


class CorePipelineAndCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.archive = Store(root / "chat-v1.sqlite3")
        self.state = BotState(root / "bot-v1.sqlite3")
        self.addCleanup(self.archive.close)
        self.addCleanup(self.state.close)
        self.archive.account({"user_id": ACCOUNT, "nickname": "测试机器人"}, {"app_version": "1.0"})
        set_receive_chat(self.archive, ACCOUNT, "group", GROUP_A, True)

    def test_config_enforces_loopback_and_valid_enums(self) -> None:
        env_path = Path(self.tmp.name) / ".env"
        env_path.write_text(
            "QQ_BRIDGE=napcat\n"
            "NAPCAT_TRANSPORT=http\n"
            "NAPCAT_URL=http://127.0.0.1:3000\n"
            "BOT_MODEL_URL=http://127.0.0.1:1234/v1\n"
            "BOT_MODEL_ID=local-model\n"
            "BOT_REPLY_ENGINE=autonomous\n"
            "BOT_PROMPT_VERSION=human-v1\n"
            "BOT_SEND_ENABLED=false\n"
            "BOT_LIVE_SINCE=1700000000\n"
            "BOT_FOLLOWUPS_ENABLED=true\n",
            encoding="utf-8",
        )
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env(env_path)
            self.assertEqual(cfg.bot_reply_engine, "autonomous")
            self.assertEqual(cfg.bot_prompt_version, "human-v1")
            self.assertEqual(cfg.bot_live_since, 1700000000)
            self.assertTrue(cfg.bot_followups_enabled)

        bad_env = Path(self.tmp.name) / ".env.bad"
        bad_env.write_text(
            "BOT_MODEL_URL=https://remote.example/v1\nBOT_MODEL_ID=remote\n",
            encoding="utf-8",
        )
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ArchiveError):
                Config.from_env(bad_env)

    def test_event_auth_and_pipeline_dry_run_vs_live_send(self) -> None:
        self.assertTrue(event_authorized("secret", "Bearer secret", "", b"{}"))
        self.assertFalse(event_authorized("secret", "Bearer wrong", "", b"{}"))

        self.state.add_reply("/ping", "direct", {"text": "pong"}, account_id=ACCOUNT, group_id=GROUP_A)

        # 未开启回复权限时只能 dry_run
        ev1 = make_mention_event(1, "/ping", sent_at=2000)
        self.assertEqual(ingest(self.archive, ev1, self.state), "stored")
        job1 = self.state.queued()[0]
        sender = FakeSender()
        pipeline = BotPipeline(self.archive, self.state, RegistryDecisionModel(), None, sender, live_since=1500)
        self.assertEqual(asyncio.run(pipeline.process(job1)), "dry_run")
        self.assertEqual(sender.sent, [])

        # 开启回复权限后：早于 live_since 仍保持 dry_run，晚于 live_since 允许真实发送
        set_reply_allowed_group(self.archive, ACCOUNT, GROUP_A, True)
        ev_old = make_mention_event(2, "/ping", sent_at=1000)
        self.assertEqual(ingest(self.archive, ev_old, self.state), "stored")
        job_old = self.state.queued()[0]
        self.assertEqual(asyncio.run(pipeline.process(job_old)), "dry_run")

        ev_live = make_mention_event(3, "/ping", sent_at=2000)
        self.assertEqual(ingest(self.archive, ev_live, self.state), "stored")
        job_live = self.state.queued()[0]
        self.assertEqual(asyncio.run(pipeline.process(job_live)), "sent")
        self.assertEqual(len(sender.sent), 1)
        self.assertEqual(sender.sent[0][2].payload.get("text"), "pong")

    def test_preset_quick_candidates_enter_route_candidates(self) -> None:
        incoming = ContextMessage(
            GROUP_A, "10", USER_A, "群友", 2000, "这操作太强了", ("incoming",), ACCOUNT, "group",
            reply_trigger="这操作太强了",
        )
        ctx = BotContext(ACCOUNT, GROUP_A, incoming, (incoming,), (), (), ())
        options = self.state.replies_for(ACCOUNT, GROUP_A, "这操作太强了")
        shortlisted = route_candidates(ctx, options)
        texts = [opt.payload.get("text") for opt in shortlisted]
        self.assertIn("hyw", texts)
        self.assertIn("nb", texts)
        self.assertIn("666", texts)

    def test_quick_behavior_candidates_and_cli_preview(self) -> None:
        incoming = ContextMessage(
            GROUP_A, "11", USER_A, "群友", 2000, "这个参数该怎么配？", ("incoming",), ACCOUNT, "group",
            reply_trigger="这个参数该怎么配？",
        )
        ctx = BotContext(ACCOUNT, GROUP_A, incoming, (incoming,), (), (), ())
        rows = quick_candidates(ctx)
        self.assertEqual(len(rows), 14)
        chosen = resolve_candidate(ctx, "clarify.direct")
        model = FakeModel(["你想配的是模型地址还是群策略？"])
        decision = asyncio.run(reply_from_candidate(model, ctx, chosen))
        self.assertEqual(decision.method, "direct")
        self.assertIn("模型地址", decision.text)

        cli_args = quick_parser().parse_args(["--text", "测试一下", "--candidate", "answer.direct"])
        preview = asyncio.run(quick_run(cli_args))
        self.assertFalse(preview["send_authorized"])
        self.assertEqual(preview["selected_candidate"]["id"], "answer.direct")

    def test_autonomous_engine_debouncer_and_anti_detection(self) -> None:
        debouncer = AmbientDebouncer(ambient_delay=0.5, mention_delay=0.0, max_wait=1.5, burst_flush=3)
        job_ambient = BotJob("k1", ACCOUNT, GROUP_A, "20", USER_A, trigger="ambient")
        debouncer.note(ACCOUNT, GROUP_A, "ambient", now=10.0)
        self.assertAlmostEqual(debouncer.remaining(job_ambient, 0, now=10.2), 0.3, places=3)
        debouncer.note(ACCOUNT, GROUP_A, "ambient", now=10.2)
        debouncer.note(ACCOUNT, GROUP_A, "ambient", now=10.3)
        self.assertEqual(debouncer.remaining(job_ambient, 0, now=10.3), 0.0)

        guard = AntiDetectionGuard(flood_window=60, flood_limit=2)
        self.assertTrue(guard.check_flood(GROUP_A, USER_A, now=1.0))
        self.assertTrue(guard.check_flood(GROUP_A, USER_A, now=2.0))
        self.assertFalse(guard.check_flood(GROUP_A, USER_A, now=3.0))
        self.assertTrue(guard.has_disclosure("作为一个AI语言模型，我建议你检查配置。"))
        guard.record_sent(GROUP_A, "今天天气不错啊", now=10.0)
        self.assertTrue(guard.is_repetitive(GROUP_A, "今天天气不错啊"))

        # 验证自主引擎能完整走通 LLM 决策 + 生成
        set_reply_allowed_group(self.archive, ACCOUNT, GROUP_A, True)
        ev = make_mention_event(30, "今晚吃什么？", sent_at=3000)
        self.assertEqual(ingest(self.archive, ev, self.state, autonomous=True), "stored")
        job = self.state.queued()[0]
        fake_llm = FakeModel([
            json.dumps({"action": "direct"}, ensure_ascii=False),
            "随便整点炒饭或者面条都行。",
        ])
        sender = FakeSender()
        pipeline = BotPipeline(
            self.archive,
            self.state,
            AutonomousDecisionModel(fake_llm),
            AutonomousReplyModel(fake_llm),
            sender,
            anti_detection=AntiDetectionGuard(),
            autonomous=True,
        )
        self.assertEqual(asyncio.run(pipeline.process(job)), "sent")
        self.assertEqual(sender.sent[0][2].text, "随便整点炒饭或者面条都行。")

    def test_cli_init_and_global_presets_and_policy(self) -> None:
        root = Path(self.tmp.name)
        env_file = root / "cli.env"
        archive_db = root / "cli-chat.sqlite3"
        bot_db = root / "cli-bot.sqlite3"
        env_file.write_text(
            f"ARCHIVE_DB={archive_db}\nBOT_DB={bot_db}\nNAPCAT_TRANSPORT=http\n",
            encoding="utf-8",
        )

        def run_cli(*argv: str) -> tuple[int, dict | list]:
            buf = io.StringIO()
            with patch.dict(os.environ, {}, clear=True), patch("sys.argv", ["slop-bot", "--env", str(env_file), *argv]):
                with redirect_stdout(buf):
                    code = cli_main()
            return code, json.loads(buf.getvalue())

        code, init_out = run_cli("init")
        self.assertEqual(code, 0)
        self.assertEqual(init_out["preset_quick_candidates"], ["hyw", "nb", "666"])

        code, global_out = run_cli("bot-global-reply-list")
        self.assertEqual(code, 0)
        self.assertEqual([row["trigger"] for row in global_out], ["hyw", "nb", "666"])

        code, seed_out = run_cli("bot-presets-seed")
        self.assertEqual(code, 0)
        self.assertEqual(seed_out["presets"], ["hyw", "nb", "666"])

    def test_cognition_models_json_extraction_and_entry_key_normalization(self) -> None:
        parsed = _parse('说明如下：\n```json\n{"read": true, "reason": "ok"}\n```', {"read", "reason"})
        self.assertTrue(parsed["read"])

        class CompactMemoryModel:
            def complete(self, system_prompt: str, context: dict) -> str:
                return json.dumps({
                    "notes": [
                        {
                            "kind": "memory",
                            "key": "群友周末聚餐计划",
                            "text": "大家商量周末去吃火锅",
                            "evidence": [1],
                        }
                    ]
                }, ensure_ascii=False)

        models = CognitionModels(CompactMemoryModel(), compact=True)  # type: ignore[arg-type]
        ref = f"{ACCOUNT}:group:{GROUP_A}:1"
        result = models.remember({
            "scope": {"account_id": ACCOUNT, "kind": "group", "peer_id": GROUP_A},
            "batch_id": "batch-1",
            "topics": [{"topic_id": "t1", "name": "聚餐", "summary": "周末安排"}],
            "messages": [
                {
                    "source_ref": ref,
                    "message_id": "1",
                    "row_id": 1,
                    "sender_id": USER_A,
                    "sender_name": "群友A",
                    "sent_at": 1700000001,
                    "text": "周末去吃火锅吧",
                }
            ],
            "selections": [{"topic_id": "t1", "source_ref": ref}],
            "existing_memory": {},
        })
        entries = result["entries"]
        self.assertEqual(len(entries), 1)
        self.assertTrue(str(entries[0]["entry_key"]).startswith("note_"))


if __name__ == "__main__":
    unittest.main()
