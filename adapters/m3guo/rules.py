"""梦三国确定性战术规则引擎。

核心理念：
- 战术“要不要报、什么时候报”由本地确定性规则决定（稳、快、0 成本、不瞎说）；
- BOSS 时间轴外置到 boss_schedule.json，版本更新改配置即可，不写死代码；
- 大脑层 LLM 只负责把这里的事件翻译成自然人话。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from adapters.m3guo.item_advisor import ItemAdvisor
from core.events import EventPriority, GameEvent, GamePhase, GameStateSnapshot

DEFAULT_BOSS_SCHEDULE_PATH = Path(__file__).with_name("boss_schedule.json")


def load_boss_schedule(mode: str = "entertainment", path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or DEFAULT_BOSS_SCHEDULE_PATH
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return dict(data.get(mode) or data.get("entertainment") or {})


class M3GuoRuleEngine:
    """将状态快照转化为优先级明确的战术与情绪事件。"""

    def __init__(self, rules_config: dict[str, Any] | None = None) -> None:
        cfg = rules_config or {}
        mode = str(cfg.get("mode", "entertainment"))
        schedule = load_boss_schedule(mode)

        self.gank_missing_sec: float = float(cfg.get("gank_missing_sec", 8.0))
        self.gank_cooldown_sec: float = float(cfg.get("gank_cooldown_sec", 18.0))
        self.boss_warn_before_sec: int = int(cfg.get("boss_warn_before_sec", 30))
        self.tower_min_enemy_dead: int = int(cfg.get("tower_min_enemy_dead", 2))
        self.farm_cooldown_sec: float = float(cfg.get("farm_cooldown_sec", 60.0))
        self.lane_tip_cooldown_sec: float = float(cfg.get("lane_tip_cooldown_sec", 90.0))

        # 优先使用显式传入的 boss_spawn_times（兼容自定义配置/单测），否则使用 boss_schedule.json
        if "boss_spawn_times" in cfg:
            self.boss_events: list[dict[str, Any]] = [
                {
                    "id": f"boss_{int(t)}",
                    "name": "炎魔" if int(t) >= 1000 else "BOSS",
                    "spawn_sec": int(t),
                    "warn_before_sec": self.boss_warn_before_sec,
                    "tip": "提前清线占视野，注意防抢。",
                }
                for t in cfg["boss_spawn_times"]
            ]
        else:
            raw_bosses = schedule.get("bosses") or [
                {"id": "boss_wave_1", "name": "第一波BOSS", "spawn_sec": 750, "warn_before_sec": 30, "tip": "提前清线占视野。"},
                {"id": "yanmo_wave_2", "name": "炎魔", "spawn_sec": 1050, "warn_before_sec": 35, "tip": "注意防抢精魄/号角。"},
            ]
            self.boss_events = list(raw_bosses)

        self.roam_window_sec: int = int(cfg.get("roam_window_sec", schedule.get("roam_window_sec", 240)))
        self.item_gold_thresholds: list[int] = [
            int(g) for g in cfg.get("item_gold_thresholds", schedule.get("item_gold_thresholds", [1800, 2800, 4200]))
        ]

        self._boss_warned: set[str] = set()
        self._lane_tip_sent = False
        self._roam_tip_sent = False
        self._prev_kills = 0
        self._prev_deaths = 0
        self._prev_gold = 0
        self._kda_primed = False
        # 同一次"从视野消失"只报一次防 Gank 预警，敌人重新出现/被击杀后才重置
        self._gank_warned: set[str] = set()
        # 出装建议：按金/局势/对面阵容给出“直接出完整装 或 先出过渡装”
        self.item_advisor = ItemAdvisor()
        self._last_item_key: tuple | None = None
        # 鹅次元风格高光与情绪状态跟踪（零额外 OCR，完全基于 KDA/血量/时间）
        self._kill_timestamps: list[float] = []
        self._kill_streak = 0
        self._low_hp_seen_at: float = -1e9

    def reset(self) -> None:
        self._boss_warned.clear()
        self._gank_warned.clear()
        self._lane_tip_sent = False
        self._roam_tip_sent = False
        self._prev_kills = 0
        self._prev_deaths = 0
        self._prev_gold = 0
        self._kda_primed = False
        self._last_item_key = None
        self._kill_timestamps.clear()
        self._kill_streak = 0
        self._low_hp_seen_at = -1e9

    def evaluate(self, snap: GameStateSnapshot) -> list[GameEvent]:
        if snap.phase != GamePhase.IN_GAME:
            return []

        events: list[GameEvent] = []
        now = snap.timestamp

        # 清理已失效的防 Gank 预警记录：敌人重新出现（失踪计时归零/变得小于阈值）或被击杀后才允许再次预警
        if snap.missing_enemies:
            self._gank_warned = {
                name
                for name in self._gank_warned
                if name in snap.missing_enemies
                and float(snap.missing_enemies[name]) >= self.gank_missing_sec
            }
        else:
            self._gank_warned.clear()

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
            pending = {
                name: float(sec)
                for name, sec in snap.missing_enemies.items()
                if float(sec) >= self.gank_missing_sec and name not in self._gank_warned
            }
            if pending:
                worst_enemy, missing_sec = max(pending.items(), key=lambda kv: kv[1])
                # 同一时刻已超时的其余敌人一并标记，避免下一帧再排队一条 P0 造成连播
                self._gank_warned.update(pending.keys())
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

        # 2. P0：极残血撤退提示（同时记录残血时刻，用于后续极限逃生喝彩）
        if snap.is_alive and snap.hp_ratio <= 0.22:
            self._low_hp_seen_at = now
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
        elif (
            snap.is_alive
            and snap.hp_ratio >= 0.45
            and 5.0 <= (now - self._low_hp_seen_at) <= 45.0
        ):
            self._low_hp_seen_at = -1e9
            events.append(
                GameEvent(
                    game=snap.game,
                    event="low_hp_escape",
                    priority=EventPriority.P3_EMOTION,
                    data={"hp_pct": int(snap.hp_ratio * 100), "highlight": True},
                    cooldown_sec=60.0,
                    timestamp=now,
                )
            )

        # 3. P1：BOSS / 炎魔刷新节点提前预警
        for boss in self.boss_events:
            boss_id = str(boss.get("id", boss.get("spawn_sec")))
            if boss_id in self._boss_warned:
                continue
            spawn_ts = int(boss["spawn_sec"])
            warn_before = int(boss.get("warn_before_sec", self.boss_warn_before_sec))
            remain = spawn_ts - snap.match_time_sec
            if 0 < remain <= warn_before:
                self._boss_warned.add(boss_id)
                events.append(
                    GameEvent(
                        game=snap.game,
                        event="boss_upcoming",
                        priority=EventPriority.P1_OBJECTIVE,
                        data={
                            "boss_id": boss_id,
                            "boss_name": str(boss.get("name", "BOSS")),
                            "spawn_sec": spawn_ts,
                            "remain_sec": int(remain),
                            "enemies_alive": snap.enemies_alive,
                            "tip": str(boss.get("tip", "")),
                        },
                        cooldown_sec=60.0,
                        timestamp=now,
                        dedupe_key=f"{snap.game}:boss_upcoming:{boss_id}",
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

        # 6. P2：游走节奏黄金期提醒（娱乐局约 4 分钟起，仅触发一次）
        if not self._roam_tip_sent and self.roam_window_sec <= snap.match_time_sec < self.roam_window_sec + 45:
            self._roam_tip_sent = True
            events.append(
                GameEvent(
                    game=snap.game,
                    event="roam_window_tip",
                    priority=EventPriority.P2_ADVICE,
                    data={"match_time_sec": int(snap.match_time_sec)},
                    cooldown_sec=120.0,
                    timestamp=now,
                )
            )

        # 7. P2：出装与刷钱节奏提醒（经济跨过关键装阈值 / 推荐出装变化且买得起；修复：透传已购装备跳过重复推荐）
        # 首次读到 KDA/经济（例如中途启动）只记录基线，不把已有战绩当成新事件播报
        if self._kda_primed and snap.is_alive and snap.gold > 0:
            owned_items = list(snap.raw_meta.get("owned_items") or [])
            advice = self.item_advisor.advise(
                gold=snap.gold,
                hero=snap.player_hero,
                enemy_heroes=list(snap.enemy_heroes),
                kills=snap.kills,
                deaths=snap.deaths,
                assists=snap.assists,
                match_time_sec=snap.match_time_sec,
                owned_items=owned_items,
            )
            advice_data = advice.event_data()
            farm_fired = False
            for threshold in self.item_gold_thresholds:
                if self._prev_gold < threshold <= snap.gold:
                    farm_fired = True
                    self._last_item_key = advice.key()
                    events.append(
                        GameEvent(
                            game=snap.game,
                            event="farm_item_ready",
                            priority=EventPriority.P2_ADVICE,
                            data={"gold": snap.gold, "threshold": threshold, **advice_data},
                            cooldown_sec=self.farm_cooldown_sec,
                            timestamp=now,
                            dedupe_key=f"{snap.game}:farm_item_ready:{threshold}",
                        )
                    )
                    break
            # 推荐变化（买得起了 / 对面冒出新的英雄导致目标装备切换 / 局势翻转）时给一次具体出装建议；
            # 金币减少（刚买完装备）时不重复播报，等下次攒起钱再说。
            if not farm_fired:
                key = advice.key()
                if key != self._last_item_key and snap.gold >= self._prev_gold:
                    self._last_item_key = key
                    events.append(
                        GameEvent(
                            game=snap.game,
                            event="item_advice",
                            priority=EventPriority.P2_ADVICE,
                            data=advice_data,
                            cooldown_sec=45.0,
                            timestamp=now,
                            dedupe_key=f"{snap.game}:item_advice:{advice.buy_item}",
                        )
                    )

        # 8. P3：情绪陪伴与高光时刻（击杀 / 连杀 / 多杀 / 逆风反杀 / 死亡）
        if self._kda_primed and snap.kills > self._prev_kills:
            delta_kills = snap.kills - self._prev_kills
            self._kill_streak += delta_kills
            self._kill_timestamps = [t for t in self._kill_timestamps if (now - t) <= 20.0]
            self._kill_timestamps.extend([now] * delta_kills)
            multi_count = len(self._kill_timestamps)

            if snap.death_streak >= 3:
                events.append(
                    GameEvent(
                        game=snap.game,
                        event="comeback_moment",
                        priority=EventPriority.P3_EMOTION,
                        data={"kills": snap.kills, "deaths": snap.deaths, "assists": snap.assists, "highlight": True},
                        cooldown_sec=20.0,
                        timestamp=now,
                    )
                )
            elif multi_count >= 2:
                events.append(
                    GameEvent(
                        game=snap.game,
                        event="multi_kill_hype",
                        priority=EventPriority.P3_EMOTION,
                        data={"multi_count": multi_count, "kills": snap.kills, "deaths": snap.deaths, "highlight": True},
                        cooldown_sec=10.0,
                        timestamp=now,
                    )
                )
            elif self._kill_streak in (3, 5, 8):
                events.append(
                    GameEvent(
                        game=snap.game,
                        event="killing_spree",
                        priority=EventPriority.P3_EMOTION,
                        data={"kill_streak": self._kill_streak, "kills": snap.kills, "deaths": snap.deaths, "highlight": True},
                        cooldown_sec=15.0,
                        timestamp=now,
                    )
                )
            else:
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
        if self._kda_primed and snap.deaths > self._prev_deaths:
            self._kill_streak = 0
            self._kill_timestamps.clear()
            self._low_hp_seen_at = -1e9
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
        self._kda_primed = True
        return events
