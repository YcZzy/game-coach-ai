"""小地图敌方头像追踪与防 Gank 消失计时器（早期通用原型，已由 minimap_enemy.py 取代）。

注意：
- 实机 `M3GuoAdapter` 使用 `adapters/m3guo/minimap_enemy.py` 中的 `MinimapEnemyTracker`；
- 本模块保留以兼容历史导出与基础单元测试，后续新功能请改 `minimap_enemy.py`。

设计要点：
1. 纯本地计算，毫秒级延迟、零云端 Token 成本；
2. 仅对「存活但未在小地图出现」的敌方单位累计消失时长；
3. 支持后续接入 OpenCV 模板匹配或轻量 YOLO，当前核心状态追踪完全可独立单测。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EnemyTrackState:
    hero_id: str
    is_alive: bool = True
    last_seen_ts: float = 0.0
    last_pos: tuple[float, float] | None = None  # 归一化坐标 (0~1, 0~1)
    missing_sec: float = 0.0


class MinimapTracker:
    """维护敌方单位小地图可见性与消失时长。"""

    def __init__(self, enemy_ids: list[str] | None = None, danger_zone_radius: float = 0.25) -> None:
        ids = enemy_ids or ["enemy_1", "enemy_2", "enemy_3", "enemy_4", "enemy_5"]
        self._states: dict[str, EnemyTrackState] = {eid: EnemyTrackState(hero_id=eid) for eid in ids}
        self._danger_zone_radius = danger_zone_radius

    def reset(self, start_ts: float = 0.0) -> None:
        for st in self._states.values():
            st.is_alive = True
            st.last_seen_ts = start_ts
            st.last_pos = None
            st.missing_sec = 0.0

    def update(
        self,
        now: float,
        visible_positions: dict[str, tuple[float, float]],
        alive_map: dict[str, bool] | None = None,
        player_pos: tuple[float, float] | None = None,
    ) -> tuple[dict[str, float], list[str]]:
        """更新一帧小地图观测结果。

        返回:
            (missing_enemies, danger_enemies_near)
            - missing_enemies: 存活但不在视野中的敌方 {hero_id: missing_sec}
            - danger_enemies_near: 距离玩家过近的敌方 [hero_id, ...]
        """
        missing: dict[str, float] = {}
        danger_near: list[str] = []

        for eid, st in self._states.items():
            if alive_map is not None and eid in alive_map:
                st.is_alive = alive_map[eid]

            if not st.is_alive:
                st.missing_sec = 0.0
                st.last_seen_ts = now
                continue

            if eid in visible_positions:
                pos = visible_positions[eid]
                st.last_pos = pos
                st.last_seen_ts = now
                st.missing_sec = 0.0
                if player_pos is not None and self._distance(pos, player_pos) <= self._danger_zone_radius:
                    danger_near.append(eid)
            else:
                if st.last_seen_ts == 0.0:
                    st.last_seen_ts = now
                st.missing_sec = max(0.0, now - st.last_seen_ts)
                if st.missing_sec > 0.0:
                    missing[eid] = st.missing_sec

        return missing, danger_near

    @property
    def states(self) -> dict[str, EnemyTrackState]:
        return self._states

    @staticmethod
    def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
