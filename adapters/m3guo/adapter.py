"""梦三国 GameAdapter 主实现。"""

from __future__ import annotations

from typing import Any

from adapters.base import GameAdapter
from adapters.m3guo.capture import crop_region, load_roi_profile
from adapters.m3guo.minimap_tracker import MinimapTracker
from adapters.m3guo.ocr_reader import OcrReader, parse_gold, parse_kda, parse_match_clock
from adapters.m3guo.rules import M3GuoRuleEngine
from core.events import GameEvent, GamePhase, GameStateSnapshot


class M3GuoAdapter(GameAdapter):
    """梦三国纯视觉适配器：双速采样（快通道小地图 + 慢通道 OCR）。"""

    game_id = "m3guo"

    def __init__(
        self,
        roi_profile: str = "default",
        slow_interval_sec: float = 2.5,
        rules_config: dict[str, Any] | None = None,
    ) -> None:
        self.regions = load_roi_profile(roi_profile)
        self.slow_interval_sec = slow_interval_sec
        self.tracker = MinimapTracker()
        self.ocr = OcrReader()
        self.rules = M3GuoRuleEngine(rules_config)
        self._last_slow_ts = -999.0
        self._match_time_sec = 0.0
        self._kda = (0, 0, 0)
        self._gold = 0

    def reset(self) -> None:
        self.tracker.reset()
        self.rules.reset()
        self._last_slow_ts = -999.0
        self._match_time_sec = 0.0
        self._kda = (0, 0, 0)
        self._gold = 0

    def process_frame(self, frame: Any, timestamp: float) -> tuple[GameStateSnapshot, list[GameEvent]]:
        # 慢通道：每隔 slow_interval_sec 识别一次时钟、KDA、金钱
        if (timestamp - self._last_slow_ts) >= self.slow_interval_sec and frame is not None:
            self._last_slow_ts = timestamp
            if "clock" in self.regions:
                clock_val = parse_match_clock(self.ocr.read_text(crop_region(frame, self.regions["clock"])))
                if clock_val is not None:
                    self._match_time_sec = clock_val
            if "kda" in self.regions:
                kda_val = parse_kda(self.ocr.read_text(crop_region(frame, self.regions["kda"])))
                if kda_val is not None:
                    self._kda = kda_val
            if "gold" in self.regions:
                gold_val = parse_gold(self.ocr.read_text(crop_region(frame, self.regions["gold"])))
                if gold_val is not None:
                    self._gold = gold_val

        # 快通道：后续在此处接入 OpenCV 模板匹配 / 轻量 YOLO 解析小地图头像位置
        visible_positions: dict[str, tuple[float, float]] = {}
        missing_enemies, danger_near = self.tracker.update(now=timestamp, visible_positions=visible_positions)

        snap = GameStateSnapshot(
            game=self.game_id,
            timestamp=timestamp,
            match_time_sec=self._match_time_sec,
            phase=GamePhase.IN_GAME,
            kills=self._kda[0],
            deaths=self._kda[1],
            assists=self._kda[2],
            gold=self._gold,
            missing_enemies=missing_enemies,
            danger_enemies_near=danger_near,
        )
        events = self.rules.evaluate(snap)
        return snap, events

    def process_snapshot(self, snap: GameStateSnapshot) -> list[GameEvent]:
        """直接基于结构化快照运行规则引擎（供 demo / 回放注入 / 单元测试使用）。"""
        return self.rules.evaluate(snap)
