import hashlib
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from database.jsonutil import ArchiveError, Json, Object, dumps, loads, obj

from .config import Config

# 采集器只允许这几个读取操作；不提供任意 action 执行入口。
READ_ACTIONS = frozenset({
    "get_login_info", "get_version_info", "get_status", "get_friend_list",
    "get_group_list", "get_recent_contact", "get_group_msg_history", "get_friend_msg_history",
})
BOT_ACTIONS = frozenset({"send_group_msg", "set_msg_emoji_like"})


class ApiError(ArchiveError):
    def __init__(self, action: str, message: str, code: int | str = ""):
        self.action, self.code, self.detail = action, code, message
        super().__init__(f"{action} 失败 [{code}]: {message}")


class NoRedirect(HTTPRedirectHandler):
    # 防止 Bearer 令牌跟随重定向发到其他地址。
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, config: Config):
        self.config = config
        self.credential = ""
        self.credential_time = 0.0
        self.opener = build_opener(NoRedirect())

    def _request(self, path: str, payload: Object | None, token: str = "") -> Object:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(self.config.url + path, headers=headers,
                          data=dumps(payload).encode() if payload is not None else None)
        try:
            with self.opener.open(request, timeout=self.config.timeout) as response:
                return obj(loads(response.read().decode("utf-8")))
        except HTTPError as error:
            raise ApiError(path, f"HTTP {error.code}，请检查地址和令牌", error.code) from error
        except (URLError, TimeoutError, UnicodeError) as error:
            raise ApiError(path, f"连接失败：{type(error).__name__}") from error

    def _login(self) -> None:
        if not self.config.token:
            raise ArchiveError("webui 模式需要在 .env 中设置 NAPCAT_TOKEN")
        password_hash = hashlib.sha256((self.config.token + ".napcat").encode()).hexdigest()
        result = self._request("/api/auth/login", {"hash": password_hash})
        data = self._unwrap_webui("auth/login", result)
        if isinstance(data, dict):
            data = data.get("Credential")
        if not isinstance(data, str) or not data:
            raise ArchiveError("WebUI 未返回有效凭证；启用 2FA 的实例需单独认证")
        self.credential, self.credential_time = data, time.monotonic()

    @staticmethod
    def _unwrap_webui(action: str, response: Object) -> Json:
        if response.get("code") != 0:
            raise ApiError(action, str(response.get("message", "WebUI 返回错误")),
                           str(response.get("code", "")))
        if "data" not in response:
            raise ApiError(action, "响应缺少 data")
        return response["data"]

    def webui(self, path: str, payload: Object | None = None) -> Json:
        if not self.credential or time.monotonic() - self.credential_time > 3300:
            self._login()
        result = self._request("/api" + path, payload, self.credential)
        if result.get("code") != 0 and result.get("message") == "Unauthorized":
            self._login()
            result = self._request("/api" + path, payload, self.credential)
        return self._unwrap_webui(path, result)

    def call(self, action: str, params: Object | None = None) -> Json:
        if action not in READ_ACTIONS:
            raise ArchiveError(f"采集器未授权执行该操作：{action}")
        return self._call_action(action, params)

    def call_bot(self, action: str, params: Object, target_group: str) -> Json:
        if action not in BOT_ACTIONS or not target_group:
            raise ArchiveError("机器人接口只允许已授权群内的消息与表情操作")
        if action == "send_group_msg" and str(params.get("group_id")) != target_group:
            raise ArchiveError("机器人发送目标群号与授权范围不符")
        return self._call_action(action, params)

    def _call_action(self, action: str, params: Object | None = None) -> Json:
        if self.config.transport == "webui":
            result = obj(self.webui("/Debug/call", {"action": action, "params": params or {}}))
        else:
            if not re.fullmatch(r"[a-z_]+", action):
                raise ArchiveError("操作名无效")
            result = self._request("/" + action, params or {}, self.config.token)
        if result.get("status") != "ok" or result.get("retcode") != 0:
            raise ApiError(action, str(result.get("wording") or result.get("message", "接口错误")),
                           str(result.get("retcode", "")))
        if "data" not in result:
            raise ApiError(action, "响应缺少 data")
        return result["data"]

    def schemas(self) -> Object:
        if self.config.transport != "webui":
            raise ArchiveError("运行时接口发现需要 webui 模式的 /api/Debug/schemas")
        return obj(self.webui("/Debug/schemas"), "运行时接口清单")
