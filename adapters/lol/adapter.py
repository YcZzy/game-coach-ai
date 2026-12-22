"""《英雄联盟》适配器骨架（预留扩展）。

后续接入时直接读取 Riot 官方合规的本地只读接口：
    https://127.0.0.1:29999/liveclientdata/allgamedata
无需任何视觉 OCR 即可拿到实时血量、装备、击杀、经济和事件流。
"""

from __future__ import annotations

from typing import Any

from adapters.base import GameAdapter
from core.events import GameEvent, GamePhase, GameStateSnapshot


class LolAdapter(GameAdapter):
    """LOL 适配器占位实现。"""

    game_id = "lol"
    LIVE_CLIENT_URL = "https://127.0.0.1:29999/liveclientdata/allgamedata"

    def process_frame(self, frame: Any, timestamp: float) -> tuple[GameStateSnapshot, list[GameEvent]]:
        snap = GameStateSnapshot(game=self.game_id, timestamp=timestamp, phase=GamePhase.IDLE_DESKTOP)
        return snap, []
