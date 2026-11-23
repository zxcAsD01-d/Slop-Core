"""文本归一化、n-gram 特征与话题饱和冷却辅助工具。"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

MAX_TEXT_CHARS = 2000
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]{2,}")
_ASCII_TERM = re.compile(r"[a-z0-9]{3,}")
STOP_CONCEPT_TERMS: frozenset[str] = frozenset({
    "什么", "怎么", "这个", "那个", "可以", "不是", "没有", "还是", "觉得", "一下",
    "就是", "真的", "确实", "然后", "因为", "所以", "不过", "其实", "应该", "时候",
    "如果", "这么", "那么", "自己", "我们", "你们", "他们", "现在", "已经", "有点",
    "直接", "感觉", "好像", "大家", "一样", "哈哈", "好的", "行吧", "没事", "知道",
    "今天", "明天", "昨天", "晚上", "刚才", "一点", "东西", "问题", "意思", "不错",
    "不会", "不用", "赶紧", "挺好", "的话", "咱们", "咱俩", "出来", "起来", "进去",
    "回去", "过来", "过去", "哪个", "哪里", "为啥",
})


def normalized(text: str) -> str:
    """将文本按 NFKC 归一化并折叠空白，用于特征匹配。"""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def ngrams(text: str) -> frozenset[str]:
    """提取文本的 1-gram 与 2-gram 字符集合，用于短句相似度召回。"""
    clean = "".join(ch for ch in normalized(text[:MAX_TEXT_CHARS]) if ch.isalnum())
    return frozenset(
        clean[idx : idx + size]
        for size in (1, 2)
        for idx in range(max(0, len(clean) - size + 1))
    )


def content_terms(text: str) -> set[str]:
    """提取文本中的实义双字中文词组与非纯数字英文词条，用于话题饱和冷却。"""
    terms: set[str] = set()
    norm = unicodedata.normalize("NFKC", text[:MAX_TEXT_CHARS]).casefold()
    for run in _CJK_RUN.findall(norm):
        for idx in range(len(run) - 1):
            bigram = run[idx : idx + 2]
            if bigram not in STOP_CONCEPT_TERMS:
                terms.add(bigram)
    for word in _ASCII_TERM.findall(norm):
        if not word.isdigit():
            terms.add(word)
    return terms


def extract_cooled_terms(
    bot_replies: Sequence[str],
    *,
    min_replies: int = 2,
    window: int = 5,
) -> frozenset[str]:
    """统计近期若干条机器人回复中反复出现的概念词，超过阈值后进入冷却禁提列表。"""
    counts: Counter[str] = Counter()
    for reply in list(bot_replies)[-max(1, window) :]:
        stripped = reply.strip()
        if not stripped:
            continue
        for term in content_terms(stripped):
            counts[term] += 1
    return frozenset(term for term, count in counts.items() if count >= min_replies)


def has_cooled_concept_reuse(
    reply_text: str,
    cooled: frozenset[str],
    *,
    incoming_text: str = "",
    last_bot_text: str = "",
) -> bool:
    """检查候选回复是否继续重复冷却概念词（允许对全新追问单次作答，禁止连续两轮重复）。"""
    if not cooled:
        return False
    overlap = content_terms(reply_text) & cooled
    if not overlap:
        return False
    inc_terms = content_terms(incoming_text) if incoming_text else set()
    last_terms = content_terms(last_bot_text) if last_bot_text else set()
    return any(not (term in inc_terms and term not in last_terms) for term in overlap)
