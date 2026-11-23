"""可热更新的回复设置。仅保存有界参数，不接受任意环境变量。"""

from dataclasses import asdict, dataclass

from .cognition_state import CognitionState
from .jsonutil import ArchiveError, Object, dumps, loads, obj


@dataclass(frozen=True)
class ReplySettings:
    memory_limit: int = 8
    parallel_reply: bool = True
    long_reply_limit: int = 240

    def as_json(self) -> Object:
        return asdict(self)

    @classmethod
    def parse(cls, data: Object) -> 'ReplySettings':
        if set(data) != {'memory_limit', 'parallel_reply', 'long_reply_limit'}:
            raise ArchiveError('只接受记忆条数、并行草稿开关和长答字数')
        memory, parallel, long = data['memory_limit'], data['parallel_reply'], data['long_reply_limit']
        if type(memory) is not int or not 1 <= memory <= 20:
            raise ArchiveError('记忆条数必须为 1–20 的整数')
        if type(parallel) is not bool:
            raise ArchiveError('并行草稿开关必须为布尔值')
        if type(long) is not int or not 81 <= long <= 360:
            raise ArchiveError('长答上限必须为 81–360 字')
        return cls(memory, parallel, long)


class BotSettings:
    def __init__(self, state: CognitionState):
        self.state = state

    def current(self) -> ReplySettings:
        data = self.state.get_meta('reply_settings')
        return ReplySettings.parse(obj(loads(data))) if data else ReplySettings()

    def update(self, data: Object) -> ReplySettings:
        settings = ReplySettings.parse(data)
        self.state.set_meta('reply_settings', dumps(settings.as_json()))
        return settings
