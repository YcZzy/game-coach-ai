"""《梦三国 2》统一事件协议与游戏状态数据结构。

感知层（纯外置视觉 + OCR + 规则引擎）输出结构化事件，
彻底解耦画面识别与大脑/语音层。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import time
from typing import Any


class EventPriority(IntEnum):
    """事件优先级（数值越小优先级越高）。"""

    P0_EMERGENCY = 0  # 救命预警（防 Gank、极残血），可打断一切
    P1_OBJECTIVE = 1  # 关键节点（BOSS 刷新、推塔时机）
    P2_ADVICE = 2     # 常规建议（对线、刷钱节奏、出装）
    P3_EMOTION = 3    # 情绪陪伴（击杀喝彩、死亡吐槽/安慰、闲聊）


class GamePhase(str, Enum):
    """对局生命周期阶段。"""

    IDLE_DESKTOP = "idle_desktop"
    PRE_GAME = "pre_game"
    IN_GAME = "in_game"
    POST_GAME = "post_game"


@dataclass(slots=True)
class GameStateSnapshot:
    """单帧/周期聚合后的游戏状态快照。"""

    game: str
    timestamp: float = field(default_factory=time.time)
    match_time_sec: float = 0.0
    phase: GamePhase = GamePhase.IDLE_DESKTOP

    # 玩家自身状态
    player_hero: str = ""
    lane_enemy_hero: str = ""
    hp_ratio: float = 1.0
    is_alive: bool = True
    is_overextended: bool = False  # 是否压线过深（离己方安全区远）
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    gold: int = 0
    death_streak: int = 0

    # 全局/敌方状态
    enemies_alive: int = 5
    missing_enemies: dict[str, float] = field(default_factory=dict)  # role/hero -> missing_sec
    danger_enemies_near: list[str] = field(default_factory=list)
    enemy_heroes: list[str] = field(default_factory=list)  # 已识别到的敌方英雄（选人阵容/小地图头像）
    raw_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GameEvent:
    """统一游戏事件。"""

    game: str
    event: str
    priority: EventPriority
    data: dict[str, Any] = field(default_factory=dict)
    cooldown_sec: float = 15.0
    timestamp: float = field(default_factory=time.time)
    dedupe_key: str | None = None

    def key(self) -> str:
        """用于去重与冷却计时的键。"""
        return self.dedupe_key or f"{self.game}:{self.event}"


@dataclass(slots=True)
class PersonaOutput:
    """大脑层输出给语音与 Live2D 桌宠层的统一指令。"""

    text: str
    emotion: str = "calm"       # calm | urgent | hyped | comfort | playful
    intensity: float = 0.5      # 0.0 ~ 1.0，用于驱动语速/音高和表情幅度
    priority: EventPriority = EventPriority.P2_ADVICE
    source_event: str = ""
    cache_key: str | None = None  # P0 预录语音键
    used_llm: bool = False
