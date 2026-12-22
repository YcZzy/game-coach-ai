"""梦三国确定性战术规则引擎。

核心理念：
- 战术“要不要报、什么时候报”由本地确定性规则决定（稳、快、0 成本、不瞎说）；
- 大脑层 LLM 只负责把这里的事件翻译成自然人话。
"""

from __future__ import annotations

from typing import Any

from core.events import EventPriority, GameEvent, GamePhase, GameStateSnapshot


class M3GuoRuleEngine:
    """将状态快照转化为优先级明确的战术与情绪事件。"""

    def __init__(self, rules_config: dict[str, Any] | None = None) -> None:
        cfg = rules_config or {}
        self.gank_missing_sec: float = float(cfg.get("gank_missing_sec", 8.0))
        self.gank_cooldown_sec: float = float(cfg.get("gank_cooldown_sec", 18.0))
        self.boss_warn_before_sec: int = int(cfg.get("boss_warn_before_sec", 30))
        self.tower_min_enemy_dead: int = int(cfg.get("tower_min_enemy_dead", 2))
        self.farm_cooldown_sec: float = float(cfg.get("farm_cooldown_sec", 60.0))
        self.lane_tip_cooldown_sec: float = float(cfg.get("lane_tip_cooldown_sec", 90.0))

        # 常见 BOSS / 关键节奏节点（秒，可按梦三国模式如娱乐/官渡后续配置化）
        self.boss_spawn_times: list[int] = [int(t) for t in cfg.get("boss_spawn_times", [480, 900, 1200])]
        self._boss_warned: set[int] = set()
        self._lane_tip_sent = False
        self._prev_kills = 0
        self._prev_deaths = 0
        self._prev_gold = 0

    def reset(self) -> None:
        self._boss_warned.clear()
        self._lane_tip_sent = False
        self._prev_kills = 0
        self._prev_deaths = 0
        self._prev_gold = 0

    def evaluate(self, snap: GameStateSnapshot) -> list[GameEvent]:
        if snap.phase != GamePhase.IN_GAME:
            return []

        events: list[GameEvent] = []
        now = snap.timestamp

        # 1. P0：防 Gank 预警（敌方贴近危险区 或 压线过深且敌方消失超时）
        if snap.is_alive and snap.danger_enemies_near:
            events.append(
                GameEvent(
                    game=snap.game,
                    event="gank_danger_near",
                    priority=EventPriority.P0_EMERGENCY,
                    data={"enemies": list(snap.danger_enemies_near), "hp_ratio": snap.hp_ratio},
                    cooldown_sec=self.gank_cooldown_sec,
                    timestamp=now,
                    dedupe_key=f"{snap.game}:gank_danger_near",
                )
            )
        elif snap.is_alive and snap.is_overextended and snap.missing_enemies:
            worst_enemy, missing_sec = max(snap.missing_enemies.items(), key=lambda kv: kv[1])
            if missing_sec >= self.gank_missing_sec:
                events.append(
                    GameEvent(
                        game=snap.game,
                        event="gank_warning",
                        priority=EventPriority.P0_EMERGENCY,
                        data={"missing": worst_enemy, "missing_sec": round(missing_sec, 1)},
                        cooldown_sec=self.gank_cooldown_sec,
                        timestamp=now,
                        dedupe_key=f"{snap.game}:gank_warning:{worst_enemy}",
                    )
                )

        # 2. P0：极残血撤退提示
        if snap.is_alive and snap.hp_ratio <= 0.22:
            events.append(
                GameEvent(
                    game=snap.game,
                    event="low_hp_retreat",
                    priority=EventPriority.P0_EMERGENCY,
                    data={"hp_pct": int(snap.hp_ratio * 100)},
                    cooldown_sec=20.0,
                    timestamp=now,
                )
            )

        # 3. P1：BOSS 刷新节点提前预警
        for spawn_ts in self.boss_spawn_times:
            if spawn_ts in self._boss_warned:
                continue
            remain = spawn_ts - snap.match_time_sec
            if 0 < remain <= self.boss_warn_before_sec:
                self._boss_warned.add(spawn_ts)
                events.append(
                    GameEvent(
                        game=snap.game,
                        event="boss_upcoming",
                        priority=EventPriority.P1_OBJECTIVE,
                        data={"spawn_sec": spawn_ts, "remain_sec": int(remain), "enemies_alive": snap.enemies_alive},
                        cooldown_sec=60.0,
                        timestamp=now,
                        dedupe_key=f"{snap.game}:boss_upcoming:{spawn_ts}",
                    )
                )

        # 4. P1：推塔时机（敌方减员 >= 阈值 且 我方状态健康）
        enemies_dead = 5 - snap.enemies_alive
        if snap.is_alive and enemies_dead >= self.tower_min_enemy_dead and snap.hp_ratio >= 0.45:
            events.append(
                GameEvent(
                    game=snap.game,
                    event="push_tower_window",
                    priority=EventPriority.P1_OBJECTIVE,
                    data={"enemies_dead": enemies_dead, "match_time_sec": int(snap.match_time_sec)},
                    cooldown_sec=35.0,
                    timestamp=now,
                )
            )

        # 5. P2：开局对线建议（仅触发一次）
        if not self._lane_tip_sent and snap.match_time_sec >= 15 and snap.player_hero:
            self._lane_tip_sent = True
            events.append(
                GameEvent(
                    game=snap.game,
                    event="lane_opening_tip",
                    priority=EventPriority.P2_ADVICE,
                    data={"player_hero": snap.player_hero, "enemy_hero": snap.lane_enemy_hero or "对线英雄"},
                    cooldown_sec=self.lane_tip_cooldown_sec,
                    timestamp=now,
                )
            )

        # 6. P2：刷钱节奏提醒（经济跨过关键装阈值，如 1800 / 2800 / 4200）
        if snap.is_alive and snap.gold > 0:
            for threshold in (1800, 2800, 4200):
                if self._prev_gold < threshold <= snap.gold:
                    events.append(
                        GameEvent(
                            game=snap.game,
                            event="farm_item_ready",
                            priority=EventPriority.P2_ADVICE,
                            data={"gold": snap.gold, "threshold": threshold},
                            cooldown_sec=self.farm_cooldown_sec,
                            timestamp=now,
                            dedupe_key=f"{snap.game}:farm_item_ready:{threshold}",
                        )
                    )
                    break

        # 7. P3：情绪反馈（击杀 / 死亡）
        if snap.kills > self._prev_kills:
            events.append(
                GameEvent(
                    game=snap.game,
                    event="player_kill",
                    priority=EventPriority.P3_EMOTION,
                    data={"kills": snap.kills, "deaths": snap.deaths, "assists": snap.assists},
                    cooldown_sec=8.0,
                    timestamp=now,
                )
            )
        if snap.deaths > self._prev_deaths:
            events.append(
                GameEvent(
                    game=snap.game,
                    event="player_death",
                    priority=EventPriority.P3_EMOTION,
                    data={"kills": snap.kills, "deaths": snap.deaths, "death_streak": max(1, snap.death_streak)},
                    cooldown_sec=8.0,
                    timestamp=now,
                )
            )

        self._prev_kills = snap.kills
        self._prev_deaths = snap.deaths
        self._prev_gold = snap.gold
        return events
