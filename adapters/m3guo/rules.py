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
DEFAULT_MATCHUP_GUIDES_PATH = Path(__file__).with_name("matchup_guides.json")


def load_matchup_guides(path: Path | None = None) -> dict[str, dict[str, Any]]:
    cfg_path = path or DEFAULT_MATCHUP_GUIDES_PATH
    if not cfg_path.exists():
        return {}
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return dict(data.get("heroes") or {})
    except Exception:
        return {}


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
        self.gank_missing_early_sec: float = float(cfg.get("gank_missing_early_sec", self.gank_missing_sec))
        self.gank_cooldown_sec: float = float(cfg.get("gank_cooldown_sec", 18.0))
        self.low_hp_threshold: float = float(cfg.get("low_hp_threshold", 0.22))
        self.low_hp_chase_threshold: float = float(cfg.get("low_hp_chase_threshold", 0.12))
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
        self.enable_rune_alerts: bool = bool(cfg.get("enable_rune_alerts", True))
        self.enable_stack_alerts: bool = bool(cfg.get("enable_stack_alerts", False))
        self.combat_silence_enabled: bool = bool(cfg.get("combat_silence_enabled", True))
        self.periodic_objectives: dict[str, Any] = dict(schedule.get("periodic_objectives") or {})
        self.economy_milestones: list[dict[str, Any]] = list(schedule.get("economy_milestones") or [])
        self.matchup_guides: dict[str, dict[str, Any]] = load_matchup_guides()

        self._boss_warned: set[str] = set()
        self._milestone_warned: set[str] = set()
        self._rune_warned_wave: int = -1
        self._stack_warned_min: int = -1
        self._lane_tip_sent = False
        self._roam_tip_sent = False
        self._invis_ward_sent = False
        self._prev_kills = 0
        self._prev_deaths = 0
        self._prev_assists = 0
        self._prev_gold = 0
        self._prev_hp_ratio = 1.0
        self._prev_hp_ts = -1e9
        self._last_spend_ts = -1e9
        self._last_owned_items: set[str] = set()
        self._kda_primed = False
        self.in_combat: bool = False
        # 同一次"从视野消失"只报一次防 Gank 预警，敌人重新出现/被击杀后才重置
        self._gank_warned: set[str] = set()
        # 出装建议：按金/局势/对面阵容给出“直接出完整装 或 先出过渡装”
        self.item_advisor = ItemAdvisor()
        self._last_item_key: tuple | None = None
        # 鹅次元风格高光与情绪状态跟踪（零额外 OCR，完全基于 KDA/血量/时间）
        self._kill_timestamps: list[float] = []
        self._kill_streak = 0
        self._low_hp_seen_at: float = -1e9
        self._last_kill_ts: float = -1e9

    def reset(self) -> None:
        self._boss_warned.clear()
        self._milestone_warned.clear()
        self._rune_warned_wave = -1
        self._stack_warned_min = -1
        self._gank_warned.clear()
        self._lane_tip_sent = False
        self._roam_tip_sent = False
        self._invis_ward_sent = False
        self._prev_kills = 0
        self._prev_deaths = 0
        self._prev_assists = 0
        self._prev_gold = 0
        self._prev_hp_ratio = 1.0
        self._prev_hp_ts = -1e9
        self._last_spend_ts = -1e9
        self._last_owned_items.clear()
        self._kda_primed = False
        self.in_combat = False
        self._last_item_key = None
        self._kill_timestamps.clear()
        self._kill_streak = 0
        self._low_hp_seen_at = -1e9
        self._last_kill_ts = -1e9

    def evaluate(self, snap: GameStateSnapshot) -> list[GameEvent]:
        if snap.phase != GamePhase.IN_GAME:
            return []

        events: list[GameEvent] = []
        now = snap.timestamp

        # 清理已失效的防 Gank 预警记录：敌人重新出现（失踪计时归零/变得小于阈值）或被击杀后才允许再次预警
        missing_threshold = self.gank_missing_early_sec if snap.match_time_sec < 360 else self.gank_missing_sec
        if snap.missing_enemies:
            self._gank_warned = {
                name
                for name in self._gank_warned
                if name in snap.missing_enemies
                and float(snap.missing_enemies[name]) >= missing_threshold
            }
        else:
            self._gank_warned.clear()

        near_ally_base = bool((snap.raw_meta or {}).get("near_ally_base", False))
        camera_away = bool((snap.raw_meta or {}).get("camera_away", False))
        owned_items_list = list((snap.raw_meta or {}).get("owned_items") or [])

        # 战斗态检测：3秒内血量波动 >= 0.12 或敌人贴近即视为正在激战，抑制 P2/P3 废话
        hp_drop_fast = (
            self._prev_hp_ts > -1e8
            and (now - self._prev_hp_ts) <= 3.5
            and abs(snap.hp_ratio - self._prev_hp_ratio) >= 0.12
        )
        self.in_combat = bool(snap.is_alive and (hp_drop_fast or snap.danger_enemies_near))
        self._prev_hp_ratio = snap.hp_ratio
        self._prev_hp_ts = now

        # 1. P0：防 Gank 预警（敌方贴近危险区 或 压线过深且敌方消失超时；己方基地安全区内抑制消失误报）
        if snap.is_alive and snap.danger_enemies_near:
            ev_name = "gank_danger_near"
            events.append(
                GameEvent(
                    game=snap.game,
                    event=ev_name,
                    priority=EventPriority.P0_EMERGENCY,
                    data={
                        "enemies": list(snap.danger_enemies_near),
                        "hp_ratio": snap.hp_ratio,
                        "camera_away": camera_away,
                    },
                    cooldown_sec=self.gank_cooldown_sec,
                    timestamp=now,
                    dedupe_key=f"{snap.game}:{ev_name}",
                )
            )
        elif snap.is_alive and snap.is_overextended and not near_ally_base and snap.missing_enemies:
            pending = {
                name: float(sec)
                for name, sec in snap.missing_enemies.items()
                if float(sec) >= missing_threshold and name not in self._gank_warned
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

        # 2. P0：极残血撤退提示（人数大幅占优/刚拿击杀追击期自动放宽阈值，减少越塔收割误喊撤退）
        in_advantage_chase = (snap.enemies_alive <= 2) or (
            self._last_kill_ts > -1e8 and (now - self._last_kill_ts) <= 8.0
        )
        effective_low_hp = self.low_hp_chase_threshold if in_advantage_chase else self.low_hp_threshold
        if snap.is_alive and snap.hp_ratio <= effective_low_hp:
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

        # 5. P2：开局对线建议（仅触发一次，自动附加 matchup_guides.json 的对位锦囊）
        if not self._lane_tip_sent and snap.match_time_sec >= 15 and snap.player_hero:
            self._lane_tip_sent = True
            enemy_nm = snap.lane_enemy_hero or "对线英雄"
            matchup = self.matchup_guides.get(snap.lane_enemy_hero or "", {})
            matchup_tip = str(matchup.get("lane_vs") or "")
            events.append(
                GameEvent(
                    game=snap.game,
                    event="lane_opening_tip",
                    priority=EventPriority.P2_ADVICE,
                    data={
                        "player_hero": snap.player_hero,
                        "enemy_hero": enemy_nm,
                        "matchup_tip": matchup_tip,
                    },
                    cooldown_sec=self.lane_tip_cooldown_sec,
                    timestamp=now,
                )
            )

        # 5.5 P2：河道精元周期提醒（每 2 分钟，仅非激战期播报；可选开关）
        if self.enable_rune_alerts and snap.is_alive and not self.in_combat:
            r_first = int(self.periodic_objectives.get("rune_first_sec", 120))
            r_int = max(30, int(self.periodic_objectives.get("rune_interval_sec", 120)))
            r_warn = int(self.periodic_objectives.get("rune_warn_before_sec", 20))
            if snap.match_time_sec >= r_first - r_warn and snap.match_time_sec <= 720:
                wave = int((snap.match_time_sec + r_warn - r_first) // r_int)
                target_sec = r_first + wave * r_int
                remain = target_sec - snap.match_time_sec
                if wave >= 0 and wave != self._rune_warned_wave and 0 < remain <= r_warn:
                    self._rune_warned_wave = wave
                    events.append(
                        GameEvent(
                            game=snap.game,
                            event="rune_upcoming",
                            priority=EventPriority.P2_ADVICE,
                            data={"remain_sec": int(remain), "wave": wave + 1},
                            cooldown_sec=60.0,
                            timestamp=now,
                            dedupe_key=f"{snap.game}:rune_upcoming:{wave}",
                        )
                    )

        # 5.6 P2：敌方隐身威胁 -> 提醒买反隐孔明灯
        if not self._invis_ward_sent and snap.match_time_sec >= 240 and not self.in_combat and snap.enemy_heroes:
            invis_hits = [
                nm for nm in snap.enemy_heroes if "invis" in (self.matchup_guides.get(nm, {}).get("threat_tags") or [])
            ]
            if invis_hits:
                self._invis_ward_sent = True
                events.append(
                    GameEvent(
                        game=snap.game,
                        event="enemy_invisible_ward_tip",
                        priority=EventPriority.P2_ADVICE,
                        data={"enemies": invis_hits[:2]},
                        cooldown_sec=180.0,
                        timestamp=now,
                    )
                )

        # 5.7 P2：经济里程碑提醒（如 15/25 分钟采矿钓鱼翻倍）
        if not self.in_combat:
            for ms in self.economy_milestones:
                ms_id = str(ms.get("id") or ms.get("sec"))
                ms_sec = int(ms.get("sec") or 0)
                if ms_sec > 0 and ms_id not in self._milestone_warned and ms_sec <= snap.match_time_sec < ms_sec + 30:
                    self._milestone_warned.add(ms_id)
                    events.append(
                        GameEvent(
                            game=snap.game,
                            event="economy_milestone",
                            priority=EventPriority.P2_ADVICE,
                            data={"label": str(ms.get("label") or "")},
                            cooldown_sec=120.0,
                            timestamp=now,
                            dedupe_key=f"{snap.game}:milestone:{ms_id}",
                        )
                    )

        # 5.8 P2：做出关键节奏装（跳石/御魔）时的强势期提醒
        if owned_items_list:
            cur_owned = set(owned_items_list)
            newly_bought = cur_owned - self._last_owned_items
            self._last_owned_items = cur_owned
            if newly_bought and self._kda_primed:
                self._last_spend_ts = now
                for item in newly_bought:
                    if any(k in item for k in ("瞬移*疾电靴", "闪耀之石", "御魔*青钢枪", "御魔*盘龙枪", "专属武器")):
                        events.append(
                            GameEvent(
                                game=snap.game,
                                event="power_spike_item",
                                priority=EventPriority.P2_ADVICE,
                                data={"item": item},
                                cooldown_sec=60.0,
                                timestamp=now,
                                dedupe_key=f"{snap.game}:spike:{item}",
                            )
                        )
                        break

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
            if snap.gold < self._prev_gold - 300:
                self._last_spend_ts = now
            if not farm_fired and not (self.combat_silence_enabled and self.in_combat):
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
                elif (
                    snap.gold >= 3500
                    and self._last_spend_ts > -1e8
                    and (now - self._last_spend_ts) >= 90.0
                    and not self.in_combat
                ):
                    self._last_spend_ts = now
                    events.append(
                        GameEvent(
                            game=snap.game,
                            event="economy_idle_remind",
                            priority=EventPriority.P2_ADVICE,
                            data={"gold": snap.gold, "buy_item": advice.buy_item, "target_item": advice.target_item},
                            cooldown_sec=90.0,
                            timestamp=now,
                        )
                    )

        # 8. P3：情绪陪伴与高光时刻（击杀 / 连杀 / 多杀 / 逆风反杀 / 助攻 / 死亡）
        if self._kda_primed and snap.kills > self._prev_kills:
            delta_kills = snap.kills - self._prev_kills
            self._last_kill_ts = now
            self._kill_streak += delta_kills
            self._kill_timestamps = [t for t in self._kill_timestamps if (now - t) <= 12.0]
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
        if self._kda_primed and snap.assists >= self._prev_assists + 2 and snap.kills == self._prev_kills:
            events.append(
                GameEvent(
                    game=snap.game,
                    event="assist_cheer",
                    priority=EventPriority.P3_EMOTION,
                    data={"assists": snap.assists, "kills": snap.kills, "deaths": snap.deaths},
                    cooldown_sec=35.0,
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
        self._prev_assists = snap.assists
        self._prev_gold = snap.gold
        self._kda_primed = True
        return events
