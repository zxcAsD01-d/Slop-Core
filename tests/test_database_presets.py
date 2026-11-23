"""数据库层、群策略、词库与预设快速候选（hyw / nb / 666）单元测试。"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path

from database import (
    PRESET_QUICK_CANDIDATES,
    PRESET_QUICK_KEYS,
    BotState,
    LexiconAutoIngestor,
    Store,
    TopicLibrary,
    audit_polluted_memories,
    clean_polluted_memories,
    message_ref,
)
from database.foundation import group_people, person, summary
from database.foundation import initialize as init_foundation
from database.jsonutil import ArchiveError
from database.policy import (
    can_ambient_group,
    can_preview_group,
    can_proactive_group,
    can_receive_chat,
    can_send_group,
    cognition_groups,
    configured_live_groups,
    configured_proactive_groups,
    grant_learning_group,
    set_ambient_allowed_group,
    set_proactive_allowed_group,
    set_receive_chat,
    set_reply_allowed_group,
    set_strict_receive,
)
from database.settings import BotSettings

ACCOUNT = "10000"
GROUP_A = "100001"
GROUP_B = "100002"
USER_A = "20001"
USER_B = "20002"


def make_group_msg(
    mid: int,
    text: str,
    *,
    group_id: str = GROUP_A,
    sender_id: str = USER_A,
    sender_name: str = "测试群友",
    sent_at: int | None = None,
) -> dict:
    return {
        "post_type": "message",
        "message_type": "group",
        "self_id": int(ACCOUNT),
        "group_id": int(group_id),
        "user_id": int(sender_id),
        "message_id": mid,
        "real_seq": mid,
        "time": int(time.time()) if sent_at is None else sent_at,
        "raw_message": text,
        "message": [{"type": "text", "data": {"text": text}}],
        "sender": {"user_id": int(sender_id), "nickname": sender_name},
    }


class DatabasePresetsAndStorageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.archive = Store(root / "chat-v1.sqlite3")
        self.state = BotState(root / "bot-v1.sqlite3")
        self.addCleanup(self.archive.close)
        self.addCleanup(self.state.close)
        self.archive.account({"user_id": ACCOUNT, "nickname": "测试机器人"}, {"app_version": "1.0"})

    def test_preset_quick_candidates_seeded_on_fresh_bot_state(self) -> None:
        self.assertEqual(PRESET_QUICK_KEYS, ("hyw", "nb", "666"))
        self.assertEqual(len(PRESET_QUICK_CANDIDATES), 3)

        options = self.state.global_replies_all()
        triggers = [opt.trigger_text for opt in options]
        texts = [opt.payload.get("text") for opt in options]
        self.assertEqual(triggers, ["hyw", "nb", "666"])
        self.assertEqual(texts, ["hyw", "nb", "666"])
        for opt in options:
            self.assertEqual(opt.kind, "direct")
            self.assertEqual(opt.registry_scope, "global")
            self.assertGreaterEqual(len(opt.usage_scenario), 12)

        # 幂等写入：重复调用不会产生重复条目
        first_ids = [opt.registry_id for opt in options]
        second_ids = self.state.seed_preset_quick_candidates()
        self.assertEqual(first_ids, second_ids)
        self.assertEqual(len(self.state.global_replies_all()), 3)

    def test_preset_not_reseeded_after_manual_disable_and_reopen(self) -> None:
        root = Path(self.tmp.name)
        db_path = root / "reopen-bot.sqlite3"
        first = BotState(db_path)
        hyw = next(opt for opt in first.global_replies_all() if opt.trigger_text == "hyw")
        with first.db:
            first.db.execute("UPDATE bot_reply_registry SET enabled=0 WHERE id=?", (hyw.registry_id,))
        first.close()

        reopened = BotState(db_path)
        self.addCleanup(reopened.close)
        remaining = [opt.trigger_text for opt in reopened.global_replies_all()]
        self.assertEqual(remaining, ["nb", "666"])

    def test_seed_presets_false_starts_empty(self) -> None:
        empty_state = BotState(Path(self.tmp.name) / "empty-bot.sqlite3", seed_presets=False)
        self.addCleanup(empty_state.close)
        self.assertEqual(empty_state.global_replies_all(), [])

    def test_replies_for_merges_group_and_preset_global_options(self) -> None:
        group_opt_id = self.state.add_reply(
            "你好", "direct", {"text": "在呢"}, account_id=ACCOUNT, group_id=GROUP_A
        )
        merged = self.state.replies_for(ACCOUNT, GROUP_A, "hyw")
        by_text = {opt.payload.get("text"): opt for opt in merged}
        self.assertIn("在呢", by_text)
        self.assertIn("hyw", by_text)
        self.assertIn("nb", by_text)
        self.assertIn("666", by_text)
        self.assertEqual(by_text["在呢"].registry_scope, "group")
        self.assertEqual(by_text["在呢"].option_id, group_opt_id)
        self.assertEqual(by_text["hyw"].registry_scope, "global")

        self.state.increment_reply(ACCOUNT, GROUP_A, by_text["hyw"].option_id, merged)
        refreshed = next(opt for opt in self.state.global_replies_all() if opt.trigger_text == "hyw")
        self.assertEqual(refreshed.usage_count, 1)

    def test_archive_store_fts_conflict_and_foundation(self) -> None:
        self.archive.target(ACCOUNT, "group", GROUP_A, "测试群A")
        self.archive.target(ACCOUNT, "group", GROUP_B, "测试群B")
        with self.archive.db:
            self.assertTrue(
                self.archive.message(ACCOUNT, "group", GROUP_A, make_group_msg(1, "今晚八点开会", sent_at=1000), "event")
            )
            self.assertFalse(
                self.archive.message(ACCOUNT, "group", GROUP_A, make_group_msg(1, "今晚八点开会", sent_at=1000), "event")
            )
            self.assertTrue(
                self.archive.message(
                    ACCOUNT, "group", GROUP_B, make_group_msg(2, "群B消息", group_id=GROUP_B, sent_at=1010), "event"
                )
            )
        rows = self.archive.query(ACCOUNT, "group", GROUP_A, 10, text="八点")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["text"], "今晚八点开会")

        # 相同短 ID 出现不同 real_seq 必须报错阻断覆盖
        conflict = make_group_msg(1, "篡改", sent_at=1000)
        conflict["real_seq"] = 999
        with self.assertRaises(ArchiveError):
            with self.archive.db:
                self.archive.message(ACCOUNT, "group", GROUP_A, conflict, "history")

        init_foundation(self.archive)
        info = summary(self.archive, ACCOUNT)
        self.assertEqual(info["groups"], 2)
        self.assertEqual(len(group_people(self.archive, ACCOUNT, GROUP_A)), 1)
        self.assertEqual(len(person(self.archive, ACCOUNT, USER_A)["sources"]), 2)

    def test_group_policy_cascading_and_strict_mode(self) -> None:
        self.assertFalse(can_send_group(self.archive, ACCOUNT, GROUP_A))
        self.assertFalse(can_preview_group(self.archive, ACCOUNT, GROUP_A))

        set_strict_receive(self.archive, ACCOUNT, True)
        self.assertFalse(can_receive_chat(self.archive, ACCOUNT, "group", GROUP_A))

        # 未开启接收时禁止开启回复
        with self.assertRaises(ArchiveError):
            set_reply_allowed_group(self.archive, ACCOUNT, GROUP_A, True)

        set_receive_chat(self.archive, ACCOUNT, "group", GROUP_A, True)
        self.assertTrue(can_receive_chat(self.archive, ACCOUNT, "group", GROUP_A))
        self.assertTrue(can_preview_group(self.archive, ACCOUNT, GROUP_A))
        self.assertFalse(can_send_group(self.archive, ACCOUNT, GROUP_A))
        self.assertIn(GROUP_A, cognition_groups(self.archive, ACCOUNT))

        set_reply_allowed_group(self.archive, ACCOUNT, GROUP_A, True)
        set_ambient_allowed_group(self.archive, ACCOUNT, GROUP_A, True)
        set_proactive_allowed_group(self.archive, ACCOUNT, GROUP_A, True)
        self.assertTrue(can_send_group(self.archive, ACCOUNT, GROUP_A))
        self.assertTrue(can_ambient_group(self.archive, ACCOUNT, GROUP_A))
        self.assertTrue(can_proactive_group(self.archive, ACCOUNT, GROUP_A))
        self.assertEqual(configured_live_groups(self.archive, ACCOUNT, True), [GROUP_A])
        self.assertEqual(configured_proactive_groups(self.archive, ACCOUNT, True), [GROUP_A])

        # 关闭回复级联关闭主动发起
        set_reply_allowed_group(self.archive, ACCOUNT, GROUP_A, False)
        self.assertFalse(can_send_group(self.archive, ACCOUNT, GROUP_A))
        self.assertFalse(can_proactive_group(self.archive, ACCOUNT, GROUP_A))

        # 只读学习群授权
        self.archive.target(ACCOUNT, "group", GROUP_B, "学习群")
        grant_learning_group(self.archive, ACCOUNT, GROUP_B)
        self.assertIn(GROUP_B, cognition_groups(self.archive, ACCOUNT))
        self.assertFalse(can_send_group(self.archive, ACCOUNT, GROUP_B))

    def test_lexicon_isolation_and_mining(self) -> None:
        self.archive.target(ACCOUNT, "group", GROUP_A, "群A")
        self.archive.target(ACCOUNT, "group", GROUP_B, "群B")
        lex = self.state.lexicon
        lex.upsert(
            ACCOUNT,
            group_id="",
            term="hyw",
            aliases=["何意味"],
            referent="网络梗缩写",
            meaning="表示没听懂或吐槽",
        )
        lex.upsert(
            ACCOUNT,
            group_id=GROUP_A,
            term="咕咕",
            meaning="临时放鸽子",
            usage_hint="轻松调侃即可",
        )
        lex.upsert(ACCOUNT, group_id=GROUP_B, term="摸鱼", meaning="划水休息")

        hits_a = lex.match_texts(ACCOUNT, GROUP_A, ["他又咕咕了，真是hyw，而且摸鱼了"])
        self.assertEqual([h["term"] for h in hits_a], ["咕咕", "hyw"])
        # ASCII 词边界：whywhat 不得误匹配 hyw
        hits_b = lex.match_texts(ACCOUNT, GROUP_B, ["whywhat 正在摸鱼"])
        self.assertEqual([h["term"] for h in hits_b], ["摸鱼"])

        with self.archive.db:
            for idx, (uid, txt) in enumerate(
                [
                    (USER_A, "这波又是神秘代码搞的"),
                    (USER_B, "神秘代码今天发力了"),
                    (USER_A, "感觉神秘代码又出活了"),
                ],
                1,
            ):
                self.archive.message(ACCOUNT, "group", GROUP_A, make_group_msg(idx, txt, sender_id=uid), "event")
        mined = lex.mine_candidates(self.archive, ACCOUNT, GROUP_A, message_limit=50, top_k=10)
        self.assertTrue(any("神秘" in str(item["term"]) for item in mined))

        # 自动入库：通过语义核验的群梗以 source='auto' 入库，普通词被拒并进入冷却
        class FakeLexiconModel:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def complete_task(self, task: str, system_prompt: str, context: dict) -> str:
                term = str(context.get("term", ""))
                self.calls.append(term)
                if term == "神秘代码":
                    return json.dumps({
                        "is_slang": True,
                        "referent": "临时脚本代称",
                        "meaning": "群友戏称某个临时拼出来的自动化脚本",
                        "usage_hint": "顺手调侃即可",
                        "aliases": ["神密代码"],
                        "confidence": 82,
                    }, ensure_ascii=False)
                return '{"is_slang": false}'

        ingestor = LexiconAutoIngestor(cooldown_seconds=3600.0)
        fake_model = FakeLexiconModel()
        res1 = asyncio.run(
            ingestor.ingest_group(self.archive, lex, ACCOUNT, GROUP_A, fake_model, max_candidates=12)
        )
        self.assertEqual(len(res1["added"]), 1)
        self.assertEqual(res1["added"][0]["source"], "auto")
        # 再次调用时已入库词条与已拒绝词条均不会重复请求模型
        calls_before = len(fake_model.calls)
        res2 = asyncio.run(
            ingestor.ingest_group(self.archive, lex, ACCOUNT, GROUP_A, fake_model, max_candidates=12)
        )
        self.assertEqual(res2["checked"], 0)
        self.assertEqual(len(fake_model.calls), calls_before)

    def test_cognition_hygiene_and_settings(self) -> None:
        self.archive.target(ACCOUNT, "group", GROUP_A, "群A")
        with self.archive.db:
            self.archive.message(ACCOUNT, "group", GROUP_A, make_group_msg(10, "今天天气不错", sent_at=2000), "event")
        row_id = int(
            self.archive.db.execute("SELECT id FROM messages WHERE message_id='10'").fetchone()[0]
        )
        scope = (ACCOUNT, "group", GROUP_A)
        self.state.cognition.observe(*scope, "10", row_id, USER_A, False, 2000)
        batch = self.state.cognition.batch(*scope, [row_id])
        self.state.cognition.finish(
            str(batch["batch_id"]),
            *scope,
            [row_id],
            [{"topic_id": "topic-1", "name": "日常闲聊", "summary": "随口聊天气"}],
            [
                {
                    "topic_id": "topic-1",
                    "message_id": "10",
                    "row_id": row_id,
                    "sender_id": USER_A,
                    "source_ref": message_ref(*scope, "10"),
                    "score": 80,
                    "rationale": "日常寒暄",
                }
            ],
            [
                {
                    "topic_id": "topic-1",
                    "entry_key": "pref-map",
                    "category": "profile",
                    "user_id": USER_A,
                    "content": "喜欢合作地图",
                    "importance": 80,
                    "confidence": 85,
                    "evidence": [
                        {
                            "row_id": row_id,
                            "message_id": "10",
                            "sender_id": USER_A,
                            "source_ref": message_ref(*scope, "10"),
                        }
                    ],
                }
            ],
            2000,
        )
        report = audit_polluted_memories(self.state.cognition, self.archive, ACCOUNT)
        self.assertEqual(report["polluted_count"], 1)
        cleaned = clean_polluted_memories(self.state.cognition, self.archive, ACCOUNT)
        self.assertEqual(cleaned["hidden_added"], 1)
        self.assertEqual(cleaned["after"]["polluted_count"], 0)

        library = TopicLibrary(self.state.cognition, self.archive)
        self.assertEqual(len(library.cards(scope, "", 0)["cards"]), 1)

        settings = BotSettings(self.state.cognition)
        updated = settings.update({"memory_limit": 12, "parallel_reply": False, "long_reply_limit": 300})
        self.assertEqual(updated.memory_limit, 12)
        self.assertFalse(updated.parallel_reply)
        self.assertEqual(updated.long_reply_limit, 300)


if __name__ == "__main__":
    unittest.main()
