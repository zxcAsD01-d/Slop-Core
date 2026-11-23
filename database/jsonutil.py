import json
from typing import TypeAlias, cast

Json: TypeAlias = None | bool | int | float | str | list["Json"] | dict[str, "Json"]
Object: TypeAlias = dict[str, Json]


class ArchiveError(Exception):
    """可展示给操作者的采集错误。"""


def loads(text: str) -> Json:
    try:
        return cast(Json, json.loads(text))
    except json.JSONDecodeError as error:
        raise ArchiveError("服务响应不是有效 JSON，请确认连接的是正确接口") from error


def dumps(value: Json) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def obj(value: Json, label: str = "响应") -> Object:
    if not isinstance(value, dict):
        raise ArchiveError(f"{label}应为 JSON 对象")
    return value


def objects(value: Json, label: str = "响应") -> list[Object]:
    if not isinstance(value, list):
        raise ArchiveError(f"{label}应为 JSON 数组")
    return [obj(item, label) for item in value]


def identifier(value: Json, label: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value):
        raise ArchiveError(f"{label}缺失或格式错误")
    return str(value)


def integer(value: Json, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ArchiveError(f"{label}应为整数")
    try:
        return int(value)
    except ValueError as error:
        raise ArchiveError(f"{label}应为整数") from error
