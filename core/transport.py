"""异步 OneBot 11 HTTP 与 NapCat WebUI 传输层；网络或业务失败均不自动重放写操作。"""

from __future__ import annotations

import asyncio
import hashlib
import time

from aiohttp import ClientSession, ClientTimeout

from database.jsonutil import ArchiveError, Json, Object, loads, obj
from database.policy import DEBUG_READS

from .config import Config


class TokenWebUIAuth:
    """使用配置令牌维护 NapCat WebUI 会话凭证，不依赖特定容器环境。"""

    def __init__(self, http: ClientSession, upstream: str, token: str):
        self.http = http
        self.upstream = upstream.rstrip("/")
        self.token = token
        self.credential = ""
        self.issued_at = 0.0
        self.lock = asyncio.Lock()

    async def credential_for(self, rejected: str | None = None) -> str:
        async with self.lock:
            if rejected is not None and self.credential != rejected and self.credential:
                return self.credential
            if rejected is None and self.credential and time.monotonic() - self.issued_at < 2700:
                return self.credential
            if not self.token:
                raise ArchiveError("webui 模式需要在 .env 中设置 NAPCAT_TOKEN")
            password_hash = hashlib.sha256((self.token + ".napcat").encode()).hexdigest()
            async with self.http.post(
                self.upstream + "/api/auth/login",
                json={"hash": password_hash},
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise ArchiveError("NapCat 认证接口暂不可用")
                result = obj(loads(await response.text()))
            data = result.get("data")
            if isinstance(data, dict) and data.get("require2FA"):
                raise ArchiveError("NapCat 已启用 2FA，当前自动续期不支持验证码认证")
            credential = data.get("Credential") if isinstance(data, dict) else None
            if result.get("code") != 0 or not isinstance(credential, str) or not credential:
                raise ArchiveError("NapCat 认证失败，请检查 NAPCAT_TOKEN")
            self.credential = credential
            self.issued_at = time.monotonic()
            return credential


class ChatTransport:
    """统一的 OneBot / NapCat 异步调用适配器。"""

    def __init__(
        self,
        http: ClientSession,
        config: Config,
        *,
        auth: TokenWebUIAuth | None = None,
        replay_rejected_writes: bool = False,
    ):
        self.http = http
        self.config = config
        self.bridge = config.bridge
        self.replay_rejected_writes = replay_rejected_writes
        self.auth = auth or (
            TokenWebUIAuth(http, config.url, config.token) if config.transport == "webui" else None
        )

    async def webui(
        self,
        path: str,
        payload: Object | None = None,
        timeout: float = 90,
        *,
        retry_auth: bool = True,
        method: str = "POST",
    ) -> Json:
        if self.auth is None:
            raise ArchiveError("当前未配置 NapCat WebUI 认证")
        credential = await self.auth.credential_for()
        http_method = method.upper()
        req_json = None if http_method == "GET" else ({} if payload is None else payload)
        for attempt in range(2):
            async with self.http.request(
                http_method,
                self.auth.upstream + "/api" + path,
                json=req_json,
                headers={"Authorization": f"Bearer {credential}", "Connection": "close"},
                timeout=ClientTimeout(total=timeout, connect=5),
                allow_redirects=False,
            ) as response:
                result = obj(loads(await response.text()))
                rejected = response.status == 401 or (
                    result.get("code") != 0 and result.get("message") == "Unauthorized"
                )
                if rejected and attempt == 0 and retry_auth:
                    credential = await self.auth.credential_for(rejected=credential)
                    continue
                if response.status != 200 or result.get("code") != 0:
                    reason = str(result.get("message") or "NapCat 请求失败")
                    raise ArchiveError(f"{path}：{reason[:200]}")
            return result.get("data")
        raise ArchiveError("NapCat 认证失败")

    async def login_status(self) -> Object:
        if self.config.transport == "http":
            online = obj(await self.call("get_status", {})).get("online") is True
            return {
                "isLogin": online,
                "coreReady": online,
                "loginPhase": "online" if online else "offline",
            }
        return obj(await self.webui("/QQLogin/CheckLoginStatus", {}, timeout=5), "QQ 登录状态")

    async def call(self, action: str, params: Object) -> Json:
        if self.config.transport == "http":
            inner = await self._http_action(action, params)
        else:
            inner = obj(
                await self.webui(
                    "/Debug/call",
                    {"action": action, "params": params},
                    retry_auth=self.replay_rejected_writes or action in DEBUG_READS,
                ),
                "OneBot 响应",
            )
        if inner.get("status") != "ok" or inner.get("retcode") != 0:
            reason = str(inner.get("message") or inner.get("wording") or "业务失败")
            raise ArchiveError(f"{action}：{reason[:240]}")
        return inner.get("data")

    async def _http_action(self, action: str, params: Object) -> Object:
        if not action or not action.isascii() or not action.replace("_", "").isalnum():
            raise ArchiveError("无效的 OneBot 操作")
        headers = {"Authorization": "Bearer " + self.config.token} if self.config.token else {}
        async with self.http.post(
            self.config.url + "/" + action,
            json=params,
            headers=headers,
            timeout=ClientTimeout(total=self.config.timeout, connect=5),
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                raise ArchiveError(f"{action}：HTTP {response.status}")
            return obj(loads(await response.text()), "OneBot 响应")
