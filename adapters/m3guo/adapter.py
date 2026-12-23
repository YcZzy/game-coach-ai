"""梦三国 GameAdapter 主实现。"""

from __future__ import annotations

import math
import re
import threading
import time
from typing import Any

from adapters.base import GameAdapter
from adapters.m3guo.capture import crop_region, load_roi_profile
from adapters.m3guo.hud import measure_bar_ratio
from adapters.m3guo.minimap_enemy import (
    MinimapEnemyTracker,
    detect_enemy_details,
    detect_green_ally_rings,
    detect_player_marker,
    resolve_player_and_camera,
)
from adapters.m3guo.ocr_reader import (
    OcrReader,
    parse_gold,
    parse_hp,
    parse_kda,
    parse_match_clock,
    parse_team_kills,
)
from adapters.m3guo.rules import M3GuoRuleEngine
from adapters.m3guo.screen_state import (
    ScreenState,
    ScreenStateTracker,
    classify_match_result,
    classify_screen_text_with_matches,
    screen_label,
)
from core.events import GameEvent, GamePhase, GameStateSnapshot
from core.timeline_buffer import TimelineBuffer

# 对局判定：任意 HUD 小字 OCR 连续超过该时长读不到 → 视为已离开对局（结算/大厅）
# 适当放宽至 12 秒，避免 Alt+Tab、看计分板/商城短时遮挡误判对局结束
MATCH_END_GRACE_SEC = 12.0
# 血量条测量只有在对局 HUD 新鲜（近期有 OCR 成功）时才可信，避免大厅界面绿色进度条被当成残血
HUD_FRESH_SEC = 4.0
# 连续命中多少次 HUD 才认为进入对局（过滤单次误读）
MATCH_START_HITS = 2
# 对局 HUD 字段的新鲜窗口（秒）：只有窗口内成功读到的字段才参与"是否对局中"的证据判定
FIELD_FRESH_SEC = 6.0
# 非对局时全屏缩略 OCR 识别界面（城镇/房间/选英雄/结算）的间隔（秒）
SCREEN_SCAN_INTERVAL_SEC = 3.5
# HUD 字段中可作为"对局内"证据的采集字段
HUD_MATCH_FIELDS = ("clock", "kda", "gold", "team_kills", "hp_text", "hero_name")


def hud_match_evidence(fresh_fields: set[str]) -> bool:
    """判断近期成功识别到的 HUD 字段组合是否足以证明"正在对局中"。

    城镇/选人/房间界面也能在某个 ROI 里碰巧读到数字（比如城镇顶部的时钟 21:18、
    金币数字或按钮文字），所以不能凭单个字段就判定进入对局。对局 HUD 的可靠
    特征是"时钟 + KDA"或"KDA + 其它任一字段"或"时钟 + 金币 + 血量"同时可得。
    """
    fresh = set(fresh_fields)
    if "kda" in fresh and ({"clock", "gold", "team_kills", "hp_text"} & fresh):
        return True
    if "clock" in fresh and len({"gold", "team_kills", "hp_text"} & fresh) >= 2:
        return True
    return False


def update_match_presence(
    in_match: bool,
    hud_hits: int,
    hud_age_sec: float,
    *,
    grace_sec: float = MATCH_END_GRACE_SEC,
    start_hits: int = MATCH_START_HITS,
) -> bool:
    """根据 HUD OCR 新鲜度判断当前是否处于对局中（纯函数，便于单元测试）。"""
    if not in_match:
        return hud_hits >= start_hits and hud_age_sec <= grace_sec
    return hud_age_sec <= grace_sec


def stabilize_kda(
    prev: tuple[int, int, int],
    pending: tuple[int, int, int] | None,
    val: tuple[int, int, int],
    max_jump: int = 3,
) -> tuple[tuple[int, int, int], tuple[int, int, int] | None]:
    """对局中 KDA 单调不减；单次跳变过大（疑似 OCR 误读）需连续两次一致才采纳。"""
    if val[0] < prev[0] or val[1] < prev[1] or val[2] < prev[2]:
        # 数值回退必为误读（如 16 被读成 10），丢弃并清空待确认值
        return prev, None
    if all(v - p <= max_jump for v, p in zip(val, prev)):
        return val, None
    if pending is not None and val == pending:
        return val, None
    return prev, val


class M3GuoAdapter(GameAdapter):
    """梦三国纯视觉适配器：双速采样（快通道小地图 + 慢通道 OCR）。"""

    game_id = "m3guo"

    def __init__(
        self,
        roi_profile: str = "default",
        slow_interval_sec: float = 2.5,
        rules_config: dict[str, Any] | None = None,
        async_ocr: bool = False,
        release_draft_memory: bool = True,
        frame_diff_skip: bool = True,
    ) -> None:
        self.regions = load_roi_profile(roi_profile)
        self.slow_interval_sec = slow_interval_sec
        cfg = rules_config or {}
        self.tracker = MinimapEnemyTracker(
            danger_zone_radius=float(cfg.get("danger_zone_radius", 0.25)),
            respawn_sec=float(cfg.get("enemy_respawn_sec", 25.0)),
        )
        self.ocr = OcrReader()
        self.rules = M3GuoRuleEngine(rules_config)
        self.async_ocr = async_ocr
        self.release_draft_memory = bool(release_draft_memory)
        self.frame_diff_skip = bool(frame_diff_skip)
        self._last_slow_ts = -999.0
        self._match_time_sec = 0.0
        self._kda = (0, 0, 0)
        self._kda_pending: tuple[int, int, int] | None = None
        self._death_streak = 0
        self._kda_primed_for_streak = False
        self._gold = 0
        self._team_kills: int | None = None
        self._hp_ratio = 1.0
        self._is_alive = True
        self._player_hero = ""
        self._vision_warned = False
        self._frame_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._latest_frame: Any = None
        self._current_ts: float | None = None
        self._slow_stop = threading.Event()
        self._slow_thread: threading.Thread | None = None
        self._next_due: dict[str, float] = {}
        # 各 HUD 字段最近一次成功识别的时间（用于组合证据判定是否在对局中）
        self._field_ok_ts: dict[str, float] = {}
        self._field_gen = 0
        self._evidence_hits = 0
        self._last_evidence_gen = -1
        self._last_evidence_ts = 0.0
        self._hud_ok_ts = -1e9
        self._in_match = False
        # 最近一次对局时钟 OCR 是否成功；对局时钟读不到说明已回到大厅/结算，血量条不可再采信
        self._clock_ok = True
        # 结算界面 OCR 识别到的胜负结果（win | loss | draw | unknown）
        self._last_match_result = "unknown"
        # 当前界面（城镇/房间等待/选英雄/对局/结算），供日志与语音问答的状态上下文使用
        self._screen_tracker = ScreenStateTracker(confirm_hits=2, unknown_confirm_hits=3)
        # 选英雄界面分析（可选池/禁用/阵容），仅在处于选英雄界面时后台刷新
        self._draft_analyzer: Any = None
        self._draft_state: Any = None
        self._draft_next_due = 0.0
        # 对局中已识别到的敌方英雄（选人阶段敌方阵容 + 小地图头像识别），供出装建议/问答使用
        self._enemy_heroes: list[str] = []
        self._owned_items: list[str] = []
        from adapters.m3guo.item_bar import ItemBarTracker

        self._item_bar_tracker = ItemBarTracker()
        # 快通道静态帧跳过缓存（极小字节签名）
        self._last_minimap_sig: bytes | None = None
        self._last_minimap_result: tuple[
            list[tuple[float, float]],
            list[str | None],
            list[float],
            tuple[float, float] | None,
            list[tuple[float, float]],
        ] = ([], [], [], None, [])
        self.last_frame_skipped_static = False
        # 玩家本体位置 / 切屏检测 / 对线敌方推测 / 60s 黑匣子
        self._prev_player_pos: tuple[float, float] | None = None
        self._camera_away = False
        self._allies_near = 0
        self._lane_enemy_counts: dict[str, int] = {}
        self._lane_enemy_hero = ""
        self.timeline = TimelineBuffer(max_sec=60.0, maxlen=120)

    def start(self) -> None:
        """启动后台 OCR 线程（async_ocr=True 时使用），避免慢通道阻塞快通道抓帧。"""
        if not self.async_ocr or (self._slow_thread is not None and self._slow_thread.is_alive()):
            return
        self._slow_stop.clear()
        self._next_due.clear()
        self._slow_thread = threading.Thread(target=self._slow_loop, name="m3guo-slow-ocr", daemon=True)
        self._slow_thread.start()

    def stop(self) -> None:
        self._slow_stop.set()
        if self._slow_thread is not None:
            self._slow_thread.join(timeout=3.0)
            self._slow_thread = None

    def _slow_loop(self) -> None:
        # 各项小字 OCR 成本不同：时钟最勤（BOSS 时间轴依赖），英雄名最省
        intervals = {
            # 时钟读得最勤：既是 BOSS 时间轴依据，也是判断"是否还在对局中"的探针
            "clock": max(0.8, self.slow_interval_sec * 0.6),
            "gold": max(3.0, self.slow_interval_sec * 2),
            "kda": max(3.0, self.slow_interval_sec * 2),
            "team_kills": max(3.0, self.slow_interval_sec * 2),
            "hp_text": max(5.0, self.slow_interval_sec * 4),
            "hero_name": max(10.0, self.slow_interval_sec * 8),
        }
        while not self._slow_stop.is_set():
            with self._frame_lock:
                frame = self._latest_frame
            if frame is None:
                time.sleep(0.05)
                continue
            now = time.monotonic()
            did_work = False
            # 界面识别：对局中由 HUD 证据主导，不扫；非对局（或 HUD 已中断）时低频扫全屏缩略图。
            # 先扫描再读 HUD 字段：界面扫描单次 ~2.3s，先做完不阻塞开局检测的字段读取顺序。
            if not self._in_match and not self._slow_stop.is_set():
                if now >= self._next_due.get("_screen_scan", 0.0):
                    # 界面已知时降低扫描频率（省 CPU），未知时勤扫尽快识别
                    scan_interval = SCREEN_SCAN_INTERVAL_SEC if self.screen_state == ScreenState.UNKNOWN else 6.0
                    self._next_due["_screen_scan"] = now + scan_interval
                    self._scan_screen(frame)
                    did_work = True
                    now = time.monotonic()
            # 选人界面：刷新禁用/阵容/可选英雄（逐格缓存，通常只重算变化的 1-3 格，毫秒~百毫秒级）
            if (
                not self._in_match
                and self.screen_state == ScreenState.HERO_SELECT
                and not self._slow_stop.is_set()
                and now >= self._draft_next_due
            ):
                self._draft_next_due = now + 2.5
                self._refresh_draft(frame)
                did_work = True
                now = time.monotonic()
            if self._in_match and "item_bar" in self.regions and not self._slow_stop.is_set():
                if now >= self._next_due.get("_item_bar", 0.0):
                    self._next_due["_item_bar"] = now + 5.0
                    found_items = self._item_bar_tracker.detect(frame, self.regions["item_bar"])
                    if found_items:
                        self.sync_owned_items(found_items)
                    did_work = True
                    now = time.monotonic()
            # 合并节拍：若本轮已有字段触发抓帧，顺手处理 0.6s 内即将到期的其他慢 OCR 字段，减少全屏抓帧次数
            any_due = any(
                now >= self._next_due.get(n, 0.0)
                for n in intervals
                if n in self.regions and (self._in_match or n in ("clock", "kda"))
            )
            batch_lookahead = 0.6 if any_due else 0.0
            for name, period in intervals.items():
                if self._slow_stop.is_set():
                    break
                if name not in self.regions:
                    continue
                # 非对局时只需时钟/KDA 用于"是否进入对局"证据，其余小字等进局后再读，省 CPU
                if not self._in_match and name not in ("clock", "kda"):
                    continue
                if now < self._next_due.get(name, 0.0) - batch_lookahead:
                    continue
                self._next_due[name] = now + period
                self._slow_read_field(name, frame)
                did_work = True
                now = time.monotonic()
            if not did_work:
                time.sleep(0.05)

    def _slow_read_field(self, name: str, frame: Any) -> None:
        try:
            region = self.regions[name]
            crop = crop_region(frame, region)
            if name == "clock":
                val = parse_match_clock(self.ocr.read_text(crop))
                with self._state_lock:
                    if val is not None:
                        self._match_time_sec = val
                        self._clock_ok = True
                        self._mark_field_ok(name)
                    else:
                        self._clock_ok = False
            elif name == "gold":
                val = parse_gold(self.ocr.read_text(crop))
                if val is not None:
                    with self._state_lock:
                        self._gold = val
                        self._mark_field_ok(name)
            elif name == "kda":
                txt = self.ocr.read_text(crop, upscale=int(region.get("upscale", 3)))
                val = parse_kda(txt)
                if val is not None:
                    with self._state_lock:
                        prev_kda = self._kda
                        self._kda, self._kda_pending = stabilize_kda(self._kda, self._kda_pending, val)
                        if self._kda != prev_kda:
                            if self._kda_primed_for_streak:
                                if self._kda[1] > prev_kda[1]:
                                    self._death_streak += self._kda[1] - prev_kda[1]
                                elif self._kda[0] > prev_kda[0]:
                                    self._death_streak = 0
                            self._kda_primed_for_streak = True
                        elif not self._kda_primed_for_streak:
                            self._kda_primed_for_streak = True
                        self._mark_field_ok(name)
            elif name == "team_kills":
                val = parse_team_kills(self.ocr.read_text(crop, upscale=int(region.get("upscale", 3))))
                if val is not None:
                    with self._state_lock:
                        self._team_kills = val
                        self._mark_field_ok(name)
            elif name == "hero_name":
                txt = self.ocr.read_text(crop, upscale=int(region.get("upscale", 2)))
                # 保留星号及其常见 OCR 变体，兼容 25 个 "梦*" 英雄名（如 梦*关羽 / 梦*孙玲珑）
                cleaned = "".join(ch for ch in txt if ("\u4e00" <= ch <= "\u9fff") or ch in "*＊·×•∗")
                if 1 <= len(cleaned) <= 6:
                    try:
                        from adapters.m3guo import ai_kb

                        resolved = ai_kb.resolve_hero_name(cleaned)
                    except Exception:
                        resolved = cleaned.replace("＊", "*")
                    with self._state_lock:
                        self._player_hero = resolved
                        self._mark_field_ok(name)
            elif name == "hp_text":
                val = parse_hp(self.ocr.read_text(crop, upscale=int(region.get("upscale", 2))))
                if val is not None:
                    cur, mx = val
                    with self._state_lock:
                        if "hp_bar" not in self.regions:
                            self._is_alive = cur > 0
                            self._hp_ratio = max(0.0, min(1.0, cur / mx))
                        elif cur <= 0:
                            self._is_alive = False
                        self._mark_field_ok(name)
        except Exception as exc:  # 后台线程不能因单次识别异常退出
            print(f"[M3GUO:WARN] OCR {name} 失败: {exc}")

    def _effective_now(self, timestamp: float | None = None) -> float:
        """同步回放/单测时复用外部传入的帧时间戳；实时异步 OCR 使用墙上时钟。"""
        if timestamp is not None:
            return float(timestamp)
        if not self.async_ocr and self._current_ts is not None:
            return self._current_ts
        return time.time()

    def _mark_field_ok(self, name: str, now: float | None = None) -> None:
        """记录某个 HUD 字段最近一次成功识别的时间（是否算对局证据由组合判定）。"""
        with self._state_lock:
            self._field_ok_ts[name] = self._effective_now(now)
            self._field_gen += 1

    def _update_match_state(self, now: float | None = None) -> bool:
        ts = self._effective_now(now)
        with self._state_lock:
            field_ts_snap = dict(self._field_ok_ts)
            field_gen_snap = self._field_gen
        fresh = {name for name, fts in field_ts_snap.items() if ts - fts <= FIELD_FRESH_SEC}
        evidence = hud_match_evidence(fresh)

        if evidence:
            latest = max((field_ts_snap.get(name, 0.0) for name in fresh), default=0.0)
            # 只有出现了"新的字段识别结果"才计一次命中，避免同一份旧读数被多帧重复计数
            if field_gen_snap != self._last_evidence_gen:
                self._last_evidence_gen = field_gen_snap
                self._evidence_hits += 1
                self._last_evidence_ts = ts
            self._hud_ok_ts = latest

        age = ts - self._hud_ok_ts
        was_in_match = self._in_match
        self._in_match = update_match_presence(self._in_match, self._evidence_hits, age)
        if self._in_match:
            # 进入/保持对局：界面状态直接置为对局中
            self._observe_screen(ScreenState.IN_GAME, immediate=True)
        elif was_in_match:
            self._evidence_hits = 0
            self._last_evidence_gen = -1
        elif not evidence and (ts - self._last_evidence_ts) > FIELD_FRESH_SEC:
            self._evidence_hits = 0
        return self._in_match

    def _observe_screen(
        self,
        raw: ScreenState,
        *,
        immediate: bool = False,
        matches: list[str] | None = None,
    ) -> None:
        """更新界面状态；仅切换时打印日志，避免刷屏。"""
        prev = self._screen_tracker.state
        new = self._screen_tracker.observe(raw, immediate=immediate)
        if new != prev:
            detail = f"（命中关键词：{'/'.join(matches)}）" if matches else ""
            print(f"[SCREEN] 当前界面：{screen_label(new)}{detail}")
            if prev == ScreenState.HERO_SELECT and new != ScreenState.HERO_SELECT:
                # 离开选人界面：清空选人识别结果，并按配置释放 144 张头像模板内存（~15-25MB）
                self._draft_state = None
                self._draft_next_due = 0.0
                if self._draft_analyzer is not None:
                    self._draft_analyzer.reset_cache()
                    if self.release_draft_memory:
                        self._draft_analyzer = None

    def release_unused_memory(self) -> None:
        """主动释放当前非活跃阶段的视觉缓存与选人模板内存。"""
        with self._frame_lock:
            self._latest_frame = None
        self._last_minimap_sig = None
        if self.screen_state != ScreenState.HERO_SELECT and self._draft_analyzer is not None:
            self._draft_analyzer.reset_cache()
            self._draft_analyzer = None

    def needs_slow_ocr_soon(self) -> bool:
        """提示抓屏层当前是否临近慢通道 OCR / 界面扫描（否→可走 ROI-only 小区域抓屏）。"""
        if not self._in_match:
            return True
        now = time.monotonic()
        for k in self.regions:
            if k in ("minimap", "hp_bar"):
                continue
            # _slow_loop 对 item_bar 使用 "_item_bar" 键排期，避免键名错位导致永久禁用 ROI-only
            due_key = "_item_bar" if k == "item_bar" else k
            if now >= self._next_due.get(due_key, 0.0) - 0.15:
                return True
        return False

    def _refresh_draft(self, frame: Any) -> bool:
        """选英雄界面：识别可选（亮着头像）英雄 / 双方禁用 / 双方已选，变化时打印日志。"""
        try:
            if self._draft_analyzer is None:
                from adapters.m3guo.hero_select import HeroSelectAnalyzer

                self._draft_analyzer = HeroSelectAnalyzer()
            sig = self._draft_analyzer.signature(frame)
            prev = self._draft_state
            if prev is not None and not self._draft_analyzer.is_changed(prev.signature, sig):
                return False
            st = self._draft_analyzer.analyze(frame, precomputed_sig=sig)
            self._draft_state = st
            if getattr(st, "picks_enemy", None):
                self.note_enemy_heroes(list(st.picks_enemy))
            changed = (
                prev is None
                or prev.change_key() != st.change_key()
                or prev.available != st.available
                or prev.unknown_bright != st.unknown_bright
                or prev.locked_slots != st.locked_slots
            )
            if changed:
                print(f"[DRAFT] {st.summary_line()}")
            return True
        except Exception as exc:  # 后台线程不能因选人识别异常退出
            print(f"[DRAFT:WARN] 选人界面识别失败: {exc}")
            return False

    _ENEMY_NAME_RE = re.compile(r"^[\u4e00-\u9fff\*]{2,8}$")

    def note_enemy_heroes(self, names: list[str] | None) -> None:
        """记录已识别的敌方英雄名（来自选人阵容或小地图头像匹配）。"""
        if not names:
            return
        with self._state_lock:
            for raw in names:
                name = str(raw or "").replace("对面", "").replace("＊", "*").replace(" ", "").strip()
                if not name or "号" in name or not self._ENEMY_NAME_RE.match(name):
                    continue
                if name not in self._enemy_heroes:
                    self._enemy_heroes.append(name)
            if len(self._enemy_heroes) > 8:
                self._enemy_heroes = self._enemy_heroes[-8:]

    def _scan_screen(self, frame: Any) -> None:
        """全屏缩略 OCR 识别非对局界面（城镇/房间等待/选英雄/结算）。"""
        try:
            small = frame[::3, ::3]
            if not small.flags["C_CONTIGUOUS"]:
                small = small.copy()
            text = self.ocr.read_text(small, upscale=1)
        except Exception as exc:  # 后台线程不能因界面扫描失败退出
            print(f"[SCREEN:WARN] 界面识别失败: {exc}")
            return
        raw, matches = classify_screen_text_with_matches(text)
        if raw == ScreenState.RESULT:
            res = classify_match_result(text)
            if res != "unknown":
                with self._state_lock:
                    self._last_match_result = res
        self._observe_screen(raw, matches=matches)

    @property
    def in_match(self) -> bool:
        return self._in_match

    @property
    def screen_state(self) -> ScreenState:
        return self._screen_tracker.state

    @property
    def screen_label(self) -> str:
        return screen_label(self._screen_tracker.state)

    @property
    def draft_state(self) -> Any:
        """选英雄界面最近一次识别结果（HeroSelectState），不在选人界面时为 None。"""
        return self._draft_state

    def reset(self) -> None:
        self.tracker.reset()
        self.rules.reset()
        self._last_slow_ts = -999.0
        with self._state_lock:
            self._match_time_sec = 0.0
            self._kda = (0, 0, 0)
            self._kda_pending = None
            self._death_streak = 0
            self._kda_primed_for_streak = False
            self._gold = 0
            self._team_kills = None
            self._hp_ratio = 1.0
            self._is_alive = True
            self._player_hero = ""
            self._field_ok_ts = {}
            self._field_gen = 0
            self._clock_ok = True
            self._last_match_result = "unknown"
            self._enemy_heroes = []
            self._owned_items = []
        self._evidence_hits = 0
        self._last_evidence_gen = -1
        self._last_evidence_ts = 0.0
        self._hud_ok_ts = -1e9
        self._in_match = False
        self._current_ts = None
        self._screen_tracker.reset()
        self._next_due.pop("_screen_scan", None)
        self._draft_state = None
        self._draft_next_due = 0.0
        self._last_minimap_sig = None
        self._last_minimap_result = ([], [], [], None, [])
        self._prev_player_pos = None
        self._camera_away = False
        self._allies_near = 0
        self._lane_enemy_counts.clear()
        self._lane_enemy_hero = ""
        self.timeline.reset()
        with self._frame_lock:
            self._latest_frame = None
        if self._draft_analyzer is not None:
            self._draft_analyzer.reset_cache()
            if self.release_draft_memory:
                self._draft_analyzer = None

    @staticmethod
    def _minimap_signature(frame: Any, region: dict[str, float]) -> bytes | None:
        try:
            crop = crop_region(frame, region)
            if crop is None or getattr(crop, "size", 0) == 0:
                return None
            return crop[::12, ::12].tobytes()
        except Exception:
            return None

    def _run_minimap_detection(
        self, frame: Any, minimap_region: dict[str, float]
    ) -> tuple[
        list[tuple[float, float]],
        list[str | None],
        list[float],
        tuple[float, float] | None,
        list[tuple[float, float]],
    ]:
        if self.frame_diff_skip:
            sig = self._minimap_signature(frame, minimap_region)
            if sig is not None and sig == self._last_minimap_sig:
                self.last_frame_skipped_static = True
                return self._last_minimap_result
            self._last_minimap_sig = sig
        self.last_frame_skipped_static = False
        markers = detect_enemy_details(frame, minimap_region)
        visible_positions = [(m.x, m.y) for m in markers]
        enemy_labels = [f"对面{m.hero}" if m.hero else None for m in markers]
        enemy_scores = [float(m.hero_score) for m in markers]
        if any(enemy_labels):
            self.note_enemy_heroes([lb for lb in enemy_labels if lb])
        camera_pos = detect_player_marker(frame, minimap_region)
        ally_positions = detect_green_ally_rings(frame, minimap_region)
        res = (visible_positions, enemy_labels, enemy_scores, camera_pos, ally_positions)
        self._last_minimap_result = res
        return res

    def process_fast_regions(
        self,
        *,
        minimap_crop: Any,
        hp_bar_crop: Any,
        timestamp: float,
    ) -> tuple[GameStateSnapshot, list[GameEvent]]:
        """快通道 ROI-only 处理入口：直接消费小地图与血条裁剪图（无需抓取整屏 2560x1440）。"""
        self.last_frame_skipped_static = False
        self._current_ts = float(timestamp)
        if not self._update_match_state(now=timestamp):
            return (
                GameStateSnapshot(
                    game=self.game_id,
                    timestamp=timestamp,
                    match_time_sec=0.0,
                    phase=GamePhase.IDLE_DESKTOP,
                    raw_meta={"screen_state": self.screen_state.value},
                ),
                [],
            )
        full_region = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
        hp_cfg = self.regions.get("hp_bar")
        if hp_cfg is not None and hp_bar_crop is not None:
            with self._state_lock:
                clock_ts = self._field_ok_ts.get("clock", -1e9)
            hud_fresh = (self._effective_now(timestamp) - clock_ts) <= HUD_FRESH_SEC
            if hud_fresh:
                if "fill_x0" in hp_cfg and "fill_x1" in hp_cfg:
                    w_norm = max(1e-6, float(hp_cfg["w"]))
                    local_hp = {
                        "x": 0.0,
                        "y": 0.0,
                        "w": 1.0,
                        "h": 1.0,
                        "fill_x0": (float(hp_cfg["fill_x0"]) - float(hp_cfg["x"])) / w_norm,
                        "fill_x1": (float(hp_cfg["fill_x1"]) - float(hp_cfg["x"])) / w_norm,
                    }
                else:
                    # 未标定 fill_x0/fill_x1 时按整块血条 ROI 边界兜底测量，避免默认配置下静默跳过血量检测
                    local_hp = {
                        "x": 0.0,
                        "y": 0.0,
                        "w": 1.0,
                        "h": 1.0,
                        "fill_x0": 0.0,
                        "fill_x1": 1.0,
                    }
                ratio = measure_bar_ratio(hp_bar_crop, local_hp, "green")
                if ratio is None:
                    ratio = measure_bar_ratio(hp_bar_crop, local_hp, "red")
                with self._state_lock:
                    if ratio is None:
                        self._is_alive = False
                        self._hp_ratio = 0.0
                    else:
                        self._is_alive = True
                        self._hp_ratio = ratio
            else:
                with self._state_lock:
                    self._is_alive = False
                    self._hp_ratio = 0.0

        visible_positions: list[tuple[float, float]] = []
        enemy_labels: list[str | None] = []
        enemy_scores: list[float] = []
        camera_pos: tuple[float, float] | None = None
        ally_positions: list[tuple[float, float]] = []
        minimap_region = self.regions.get("minimap")
        if minimap_region is not None and minimap_crop is not None:
            try:
                visible_positions, enemy_labels, enemy_scores, camera_pos, ally_positions = self._run_minimap_detection(
                    minimap_crop, full_region
                )
            except Exception as exc:
                if not self._vision_warned:
                    self._vision_warned = True
                    print(f"[M3GUO:WARN] 小地图识别不可用（需要 opencv/numpy）: {exc}")
        return self._finalize_snapshot(
            timestamp, minimap_region, visible_positions, enemy_labels, enemy_scores, camera_pos, ally_positions
        )

    def _finalize_snapshot(
        self,
        timestamp: float,
        minimap_region: dict[str, float] | None,
        visible_positions: list[tuple[float, float]],
        enemy_labels: list[str | None],
        enemy_scores: list[float],
        camera_pos: tuple[float, float] | None,
        ally_positions: list[tuple[float, float]] | None = None,
    ) -> tuple[GameStateSnapshot, list[GameEvent]]:
        player_pos, camera_away, allies_near = resolve_player_and_camera(
            camera_pos,
            list(ally_positions or []),
            self._prev_player_pos,
        )
        if player_pos is not None:
            self._prev_player_pos = player_pos
        self._camera_away = camera_away
        self._allies_near = allies_near

        with self._state_lock:
            enemy_heroes = list(self._enemy_heroes)
            owned_items = list(self._owned_items)
            match_time_sec = self._match_time_sec
            player_hero = self._player_hero
            hp_ratio = self._hp_ratio
            is_alive = self._is_alive
            kda = self._kda
            gold = self._gold
            death_streak = self._death_streak
            team_kills = self._team_kills
            lane_enemy_hero = self._lane_enemy_hero

        # 开局 20s~150s 统计离玩家本体最近的已知敌方英雄，自动推断实机对线对手
        if (
            player_pos is not None
            and 20.0 <= match_time_sec <= 150.0
            and visible_positions
            and any(enemy_labels)
        ):
            best_d = 0.25
            best_nm = ""
            for pos, lb in zip(visible_positions, enemy_labels):
                if not lb:
                    continue
                d = math.hypot(pos[0] - player_pos[0], pos[1] - player_pos[1])
                if d < best_d:
                    best_d = d
                    best_nm = str(lb).replace("对面", "").strip()
            if best_nm:
                self._lane_enemy_counts[best_nm] = self._lane_enemy_counts.get(best_nm, 0) + 1
                top_nm, top_cnt = max(self._lane_enemy_counts.items(), key=lambda kv: kv[1])
                if top_cnt >= 2:
                    with self._state_lock:
                        self._lane_enemy_hero = top_nm
                        lane_enemy_hero = top_nm

        missing_enemies, danger_near = self.tracker.update(
            now=timestamp,
            enemy_positions=visible_positions,
            player_pos=player_pos,
            team_kills=team_kills,
            enemy_labels=enemy_labels,
            enemy_scores=enemy_scores,
        )
        is_overextended = False
        near_ally_base = False
        if player_pos is not None and minimap_region is not None:
            ax = float(minimap_region.get("ally_base_x", 0.14))
            ay = float(minimap_region.get("ally_base_y", 0.90))
            dist_ally = math.hypot(player_pos[0] - ax, player_pos[1] - ay)
            if dist_ally <= float(minimap_region.get("ally_safe_dist", 0.25)):
                near_ally_base = True
            # 只有孤立（附近队友 <= 1）且远离己方基地且未在切屏误判下才算“压线过深”
            if match_time_sec >= 30 and allies_near <= 1:
                over_dist = float(minimap_region.get("overextended_dist", 0.62))
                if dist_ally >= over_dist:
                    is_overextended = True

        snap = GameStateSnapshot(
            game=self.game_id,
            timestamp=timestamp,
            match_time_sec=match_time_sec,
            phase=GamePhase.IN_GAME,
            player_hero=player_hero,
            lane_enemy_hero=lane_enemy_hero,
            hp_ratio=hp_ratio,
            is_alive=is_alive,
            is_overextended=is_overextended,
            kills=kda[0],
            deaths=kda[1],
            assists=kda[2],
            gold=gold,
            death_streak=death_streak,
            enemies_alive=self.tracker.alive_count(timestamp) if minimap_region is not None else 5,
            missing_enemies=missing_enemies,
            danger_enemies_near=danger_near,
            enemy_heroes=enemy_heroes,
            raw_meta={
                "screen_state": ScreenState.IN_GAME.value,
                "owned_items": owned_items,
                "near_ally_base": near_ally_base,
                "camera_away": camera_away,
                "allies_near": allies_near,
            },
        )
        events = self.rules.evaluate(snap)
        missing_over = [k for k, v in missing_enemies.items() if float(v) >= self.rules.gank_missing_sec]
        self.timeline.record_snapshot(
            ts=timestamp,
            match_time_sec=match_time_sec,
            hp_ratio=hp_ratio,
            gold=gold,
            kda=kda,
            enemies_near=danger_near,
            missing_over_thresh=missing_over,
            allies_near=allies_near,
            camera_away=camera_away,
        )
        for ev in events:
            self.timeline.record_event(
                ev.event,
                detail=str(ev.data.get("enemies") or ev.data.get("missing") or ev.data.get("buy_item") or ev.data.get("boss_name") or "")[:60],
                ts=timestamp,
                match_time_sec=match_time_sec,
                hp_ratio=hp_ratio,
                gold=gold,
                kda=kda,
                enemies_near=danger_near,
                missing_over_thresh=missing_over,
                allies_near=allies_near,
                camera_away=camera_away,
            )
        return snap, events

    def process_frame(self, frame: Any, timestamp: float) -> tuple[GameStateSnapshot, list[GameEvent]]:
        self._current_ts = float(timestamp)
        if self.async_ocr:
            # 后台线程异步消费最新帧做 OCR，主线程只做毫秒级血量条测量与规则判定
            if frame is not None:
                with self._frame_lock:
                    self._latest_frame = frame
        elif (timestamp - self._last_slow_ts) >= self.slow_interval_sec and frame is not None:
            # 同步慢通道（离线回放 / 单元测试）：每隔 slow_interval_sec 识别一次时钟、KDA、金钱等小字
            self._last_slow_ts = timestamp
            for name in ("clock", "kda", "gold", "team_kills", "hero_name", "hp_text"):
                if name in self.regions:
                    self._slow_read_field(name, frame)

        # 非对局状态（大厅/结算/选人）：HUD 小字已消失，停止一切识别与规则，避免用大厅画面误报残血/抓人
        if not self._update_match_state(now=timestamp):
            return (
                GameStateSnapshot(
                    game=self.game_id,
                    timestamp=timestamp,
                    match_time_sec=0.0,
                    phase=GamePhase.IDLE_DESKTOP,
                    raw_meta={"screen_state": self.screen_state.value},
                ),
                [],
            )

        # 快通道：血量条颜色测量（每帧，无需 OCR）；仅当对局时钟近期成功识别时才可信
        if "hp_bar" in self.regions and frame is not None:
            with self._state_lock:
                clock_ts = self._field_ok_ts.get("clock", -1e9)
            hud_fresh = (self._effective_now(timestamp) - clock_ts) <= HUD_FRESH_SEC
            if hud_fresh:
                hp_cfg = self.regions["hp_bar"]
                if "fill_x0" not in hp_cfg or "fill_x1" not in hp_cfg:
                    x0 = float(hp_cfg["x"])
                    hp_cfg = {**hp_cfg, "fill_x0": x0, "fill_x1": x0 + float(hp_cfg["w"])}
                ratio = measure_bar_ratio(frame, hp_cfg, "green")
                if ratio is None:
                    ratio = measure_bar_ratio(frame, hp_cfg, "red")
                with self._state_lock:
                    if ratio is None:
                        # 血条消失：阵亡或界面切换
                        self._is_alive = False
                        self._hp_ratio = 0.0
                    else:
                        self._is_alive = True
                        self._hp_ratio = ratio
            else:
                # HUD 不再新鲜（可能刚退出对局），不采信画面里的其他绿色/红色条
                with self._state_lock:
                    self._is_alive = False
                    self._hp_ratio = 0.0

        # 快通道：小地图敌方红圈 + 白色视野框（玩家位置），纯 OpenCV 毫秒级
        visible_positions: list[tuple[float, float]] = []
        enemy_labels: list[str | None] = []
        enemy_scores: list[float] = []
        camera_pos: tuple[float, float] | None = None
        ally_positions: list[tuple[float, float]] = []
        minimap_region = self.regions.get("minimap")
        if minimap_region is not None and frame is not None:
            try:
                visible_positions, enemy_labels, enemy_scores, camera_pos, ally_positions = self._run_minimap_detection(
                    frame, minimap_region
                )
            except Exception as exc:  # 视觉依赖缺失或异常时降级为无小地图信息
                if not self._vision_warned:
                    self._vision_warned = True
                    print(f"[M3GUO:WARN] 小地图识别不可用（需要 opencv/numpy）: {exc}")
                visible_positions, enemy_labels, enemy_scores, camera_pos, ally_positions = [], [], [], None, []

        return self._finalize_snapshot(
            timestamp, minimap_region, visible_positions, enemy_labels, enemy_scores, camera_pos, ally_positions
        )

    def process_snapshot(self, snap: GameStateSnapshot) -> list[GameEvent]:
        """直接基于结构化快照运行规则引擎（供 demo / 回放注入 / 单元测试使用）。"""
        return self.rules.evaluate(snap)

    @property
    def kda(self) -> tuple[int, int, int]:
        with self._state_lock:
            return self._kda

    @property
    def match_time_sec(self) -> float:
        with self._state_lock:
            return self._match_time_sec

    @property
    def gold(self) -> int:
        with self._state_lock:
            return self._gold

    @property
    def player_hero(self) -> str:
        with self._state_lock:
            return self._player_hero

    @property
    def last_match_result(self) -> str:
        """最近一次结算界面 OCR 识别到的胜负结果（win | loss | draw | unknown）。"""
        with self._state_lock:
            return self._last_match_result

    def consume_match_result(self) -> str:
        """读取并清空最近一次识别到的结算胜负结果（避免回填到下一局）。"""
        with self._state_lock:
            res = self._last_match_result
            self._last_match_result = "unknown"
            return res

    @property
    def enemy_heroes(self) -> list[str]:
        with self._state_lock:
            return list(self._enemy_heroes)

    @property
    def owned_items(self) -> list[str]:
        with self._state_lock:
            return list(self._owned_items)

    def reload_roi_profile(self, regions: dict[str, dict[str, float]]) -> None:
        """热重载 ROI 区域配置（用于首启自动标定后无需重启立即生效）。"""
        with self._state_lock:
            self.regions = dict(regions)
            self._last_minimap_sig = None
            self._next_due.clear()

    def sync_owned_items(self, names: list[str] | None) -> int:
        """批量合并装备栏识别结果到已购装备列表，返回新增数量。"""
        added = 0
        for name in names or []:
            before = len(self.owned_items)
            canonical = self.mark_item_owned(name)
            if canonical and len(self.owned_items) > before:
                added += 1
        return added

    def mark_item_owned(self, name: str) -> str:
        """记录玩家已购买的装备（支持常用简称，避免后续重复推荐同一件）。"""
        raw = str(name or "").strip()
        if not raw:
            return ""
        canonical = raw
        try:
            from adapters.m3guo import ai_kb

            found = ai_kb.get_item(raw)
            if found:
                canonical = found[0]
        except Exception:
            pass
        with self._state_lock:
            if canonical not in self._owned_items:
                self._owned_items.append(canonical)
        return canonical

    def item_advice(self) -> Any:
        """基于当前金币/英雄/敌方阵容/局势/已购装备的实时出装建议。"""
        with self._state_lock:
            enemies = list(self._enemy_heroes)
            owned = list(self._owned_items)
        return self.rules.item_advisor.advise(
            gold=self._gold,
            hero=self._player_hero,
            enemy_heroes=enemies,
            kills=self._kda[0],
            deaths=self._kda[1],
            assists=self._kda[2],
            match_time_sec=self._match_time_sec,
            owned_items=owned,
        )
