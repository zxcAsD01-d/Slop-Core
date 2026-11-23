"""运行环境与本地模型配置加载；强制校验回环地址与开关枚举。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from database.jsonutil import ArchiveError

from .persona import PROMPT_VERSIONS


def load_env(path: Path) -> None:
    """读取本地 .env 文件，不覆盖进程内已显式设置的环境变量。"""
    if not path.exists():
        return
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ArchiveError(f"{path}:{number} 缺少等号")
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def local_model_settings(url_name: str, id_name: str) -> tuple[str, str]:
    """校验本机 OpenAI-compatible 模型地址与模型 ID 成对配置。"""
    url = os.getenv(url_name, "").strip().rstrip("/")
    model = os.getenv(id_name, "").strip()
    if bool(url) != bool(model):
        raise ArchiveError(f"{url_name} 与 {id_name} 必须同时配置")
    if url:
        parts = urlsplit(url)
        if (
            parts.scheme != "http"
            or parts.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
        ):
            raise ArchiveError(f"{url_name} 仅允许本机 loopback HTTP 地址")
    return url, model


def _parse_bool(name: str, default: str) -> bool:
    raw = os.getenv(name, default).strip().lower()
    if raw not in {"true", "false"}:
        raise ArchiveError(f"{name} 只能是 true 或 false")
    return raw == "true"


@dataclass(frozen=True)
class Config:
    """机器人运行核心与数据库配置快照。"""

    url: str
    transport: str
    token: str
    database: Path
    timeout: float = 30
    event_token: str = ""
    bot_database: Path = Path("data/bot-v1.sqlite3")
    bot_model_url: str = ""
    bot_model_id: str = ""
    bot_model_key: str = ""
    bot_send_enabled: bool = False
    bot_live_since: int = 0
    bot_followups_enabled: bool = False
    bot_decision_url: str = ""
    bot_decision_id: str = ""
    bot_decision_key: str = ""
    bot_prompt_version: str = "v1"
    bot_model_checkpoint: str = ""
    bot_decision_checkpoint: str = ""
    bot_reply_engine: str = "baseline"
    bot_humanize_delay: bool = False
    bridge: str = "napcat"

    def __post_init__(self) -> None:
        if self.bot_prompt_version not in PROMPT_VERSIONS:
            raise ArchiveError("BOT_PROMPT_VERSION 只能为 " + " 或 ".join(PROMPT_VERSIONS))
        if self.bot_reply_engine not in {"baseline", "quick", "autonomous"}:
            raise ArchiveError("BOT_REPLY_ENGINE 只能为 baseline、quick 或 autonomous")
        if self.bridge not in {"napcat", "llbot"} or (
            self.bridge == "llbot" and self.transport != "http"
        ):
            raise ArchiveError("QQ_BRIDGE 只能为 napcat 或 llbot；LLBot 需要 OneBot HTTP")

    @classmethod
    def from_env(cls, path: Path) -> Config:
        load_env(path)
        url = os.getenv("NAPCAT_URL", "http://127.0.0.1:3000").rstrip("/")
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ArchiveError("NAPCAT_URL 必须是 HTTP(S) 地址")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ArchiveError("NAPCAT_URL 不应包含认证信息、查询参数或片段")
        transport = os.getenv("NAPCAT_TRANSPORT", "http").strip()
        if transport not in {"webui", "http"}:
            raise ArchiveError("NAPCAT_TRANSPORT 只能为 webui 或 http")
        try:
            timeout = float(os.getenv("NAPCAT_TIMEOUT", "30"))
        except ValueError as error:
            raise ArchiveError("NAPCAT_TIMEOUT 必须为秒数") from error
        if not 0 < timeout <= 300:
            raise ArchiveError("NAPCAT_TIMEOUT 必须在 (0, 300] 内")
        model_url, model_id = local_model_settings("BOT_MODEL_URL", "BOT_MODEL_ID")
        decision_url, decision_id = local_model_settings("BOT_DECISION_URL", "BOT_DECISION_ID")
        send_enabled = _parse_bool("BOT_SEND_ENABLED", "false")
        live_since = os.getenv("BOT_LIVE_SINCE", "0").strip()
        if not live_since.isascii() or not live_since.isdecimal() or len(live_since) > 10:
            raise ArchiveError("BOT_LIVE_SINCE 必须为 Unix 秒时间戳，0 表示不限起始时间")
        followups_enabled = _parse_bool("BOT_FOLLOWUPS_ENABLED", "false")
        humanize_delay = _parse_bool("BOT_HUMANIZE_DELAY", "true")
        bridge = os.getenv("QQ_BRIDGE", "napcat").strip()
        token = os.getenv("LLBOT_TOKEN", "") if bridge == "llbot" else os.getenv("NAPCAT_TOKEN", "")
        return cls(
            url=url,
            transport=transport,
            token=token,
            database=Path(os.getenv("ARCHIVE_DB", "data/chat-v1.sqlite3")),
            timeout=timeout,
            event_token=os.getenv("ARCHIVE_EVENT_TOKEN", ""),
            bot_database=Path(os.getenv("BOT_DB", "data/bot-v1.sqlite3")),
            bot_model_url=model_url,
            bot_model_id=model_id,
            bot_model_key=os.getenv("BOT_MODEL_KEY", ""),
            bot_send_enabled=send_enabled,
            bot_live_since=int(live_since),
            bot_followups_enabled=followups_enabled,
            bot_decision_url=decision_url,
            bot_decision_id=decision_id,
            bot_decision_key=os.getenv("BOT_DECISION_KEY", ""),
            bot_prompt_version=os.getenv("BOT_PROMPT_VERSION", "v1").strip(),
            bot_model_checkpoint=os.getenv("BOT_MODEL_CHECKPOINT", "").strip(),
            bot_decision_checkpoint=os.getenv("BOT_DECISION_CHECKPOINT", "").strip(),
            bot_reply_engine=os.getenv("BOT_REPLY_ENGINE", "baseline").strip(),
            bot_humanize_delay=humanize_delay,
            bridge=bridge,
        )
