"""QQ 认知引用使用完整会话作用域，禁止以裸消息 ID 跨群关联。"""

from urllib.parse import quote


def scope_ref(account_id: str, kind: str, peer_id: str) -> str:
    return 'qq:' + ':'.join(quote(value, safe='') for value in (account_id, kind, peer_id))


def message_ref(account_id: str, kind: str, peer_id: str, message_id: str) -> str:
    return scope_ref(account_id, kind, peer_id) + ':message:' + quote(message_id, safe='')
