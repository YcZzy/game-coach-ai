"""游戏感知适配器抽象基类。

所有游戏插件（梦三国、LOL 等）都必须实现此接口，
向上层输出统一的对局状态快照与结构化战术/情绪事件。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from core.events import GameEvent, GameStateSnapshot


class GameAdapter(ABC):
    """通用游戏适配器接口。"""

    game_id: str

    @abstractmethod
    def process_frame(self, frame: Any, timestamp: float) -> tuple[GameStateSnapshot, list[GameEvent]]:
        """处理一帧图像（或一次 API 轮询）并返回最新快照与触发的事件列表。"""

    def reset(self) -> None:
        """新开对局时重置内部状态。"""
