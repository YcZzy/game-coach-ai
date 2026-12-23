"""核心链路单元测试（纯标准库 unittest，无额外依赖也可运行）。"""

from __future__ import annotations

import sys
import unittest

# Windows 非 UTF-8 控制台（cp1252 等）下，测试里打印中文会抛 UnicodeEncodeError，统一转 UTF-8 容错输出
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from adapters.m3guo.adapter import hud_match_evidence, stabilize_kda, update_match_presence
from adapters.m3guo.screen_state import (
    ScreenState,
    ScreenStateTracker,
    classify_screen_text,
    screen_label,
)
from adapters.m3guo.capture import list_roi_profiles, load_roi_profile, save_roi_profile
from adapters.m3guo.hud import measure_bar_ratio
from adapters.m3guo.minimap_enemy import (
    MinimapEnemyTracker,
    detect_enemy_details,
    detect_enemy_markers,
    detect_player_marker,
)
from adapters.m3guo.minimap_tracker import MinimapTracker
from adapters.m3guo.ocr_reader import parse_gold, parse_hp, parse_kda, parse_match_clock, parse_team_kills
from adapters.m3guo.rules import M3GuoRuleEngine
from brain.llm_client import FastLlmClient
from brain.match_summary import build_post_game_summary
from brain.memory_store import MatchRecord, MemoryStore
from brain.persona_manager import PersonaManager
from brain.rag_sqlite import StrategyKnowledgeBase
from core.events import EventPriority, GameEvent, GamePhase, GameStateSnapshot
from core.priority_queue import EventPriorityQueue
from core.state_machine import GameStateMachine
from tools.auto_calibrate import clamp_region, normalize_profile_key, parse_vlm_calibration_json, resolve_api_key
from ui_bridge.vtuber_client import VtuberBridgeClient
from voice.asr_client import DashScopeAsrClient, pcm_to_wav_bytes
from voice.echo_guard import is_echo_of, is_filler_transcript, should_ignore_transcript
from voice.speech_gate import SpeechGate
from voice.tts_client import TtsClient, detect_audio_ext, normalize_wav_bytes
from voice.vad_asr import VoiceInputController, compute_pcm_rms, is_speech_active
from voice.win_mic import WindowsMicListener, resolve_vk


def _pseudo_speech_frames(count: int, sample_rate: int = 16000, frame_ms: int = 30) -> list[bytes]:
    """合成近似人声的音节序列（逐帧改变频率/幅度，形成谱通量与能量起伏）。"""
    import math
    import struct

    frame_samples = int(sample_rate * frame_ms / 1000)
    freqs = (420.0, 680.0, 520.0, 900.0, 380.0, 1100.0, 760.0)
    amps = (7000, 3500, 6200, 2600, 5200, 4000, 3000)
    frames: list[bytes] = []
    for idx in range(count):
        freq = freqs[idx % len(freqs)]
        amp = amps[idx % len(amps)]
        samples = [
            int(
                amp * math.sin(2 * math.pi * freq * t / sample_rate)
                + 0.3 * amp * math.sin(2 * math.pi * 2 * freq * t / sample_rate)
            )
            for t in range(frame_samples)
        ]
        frames.append(struct.pack(f"<{frame_samples}h", *samples))
    return frames


def _steady_tone_frames(
    count: int, sample_rate: int = 16000, frame_ms: int = 30, freq: float = 440.0, amp: int = 6000
) -> list[bytes]:
    """持续长音（模拟 BGM 垫乐 / 警报 / 提示音）。"""
    import math
    import struct

    frame_samples = int(sample_rate * frame_ms / 1000)
    samples = [int(amp * math.sin(2 * math.pi * freq * t / sample_rate)) for t in range(frame_samples)]
    frame = struct.pack(f"<{frame_samples}h", *samples)
    return [frame] * count


class TestCorePipeline(unittest.TestCase):
    def test_priority_queue_ordering_cooldown_and_interrupt(self) -> None:
        q = EventPriorityQueue()
        e_low = GameEvent(game="m3guo", event="player_kill", priority=EventPriority.P3_EMOTION, cooldown_sec=10, timestamp=1.0)
        e_high = GameEvent(game="m3guo", event="gank_warning", priority=EventPriority.P0_EMERGENCY, cooldown_sec=15, timestamp=2.0)

        ok, interrupt = q.push(e_low)
        self.assertTrue(ok)
        self.assertFalse(interrupt)

        # 冷却期内重复事件必须被丢弃
        ok_dup, _ = q.push(GameEvent(game="m3guo", event="player_kill", priority=EventPriority.P3_EMOTION, cooldown_sec=10, timestamp=5.0))
        self.assertFalse(ok_dup)
        self.assertEqual(q.dropped_count, 1)

        # P0 事件触发打断并优先出队
        ok_p0, interrupt_p0 = q.push(e_high)
        self.assertTrue(ok_p0)
        self.assertTrue(interrupt_p0)
        first = q.pop()
        self.assertIsNotNone(first)
        self.assertEqual(first.event, "gank_warning")

    def test_state_machine_transitions(self) -> None:
        fsm = GameStateMachine()
        self.assertEqual(fsm.phase, GamePhase.IDLE_DESKTOP)
        self.assertTrue(fsm.transition_to(GamePhase.PRE_GAME))
        self.assertTrue(fsm.transition_to(GamePhase.IN_GAME))
        self.assertTrue(fsm.is_in_game())
        self.assertTrue(fsm.transition_to(GamePhase.POST_GAME))
        self.assertFalse(fsm.transition_to(GamePhase.IN_GAME))  # 非法直跳

    def test_minimap_tracker_missing_and_danger(self) -> None:
        tracker = MinimapTracker(enemy_ids=["mid", "jg"], danger_zone_radius=0.2)
        tracker.update(now=10.0, visible_positions={"mid": (0.5, 0.5), "jg": (0.2, 0.2)}, player_pos=(0.8, 0.8))
        # mid 消失 9 秒，jg 靠近玩家
        missing, near = tracker.update(now=19.0, visible_positions={"jg": (0.75, 0.78)}, player_pos=(0.8, 0.8))
        self.assertAlmostEqual(missing["mid"], 9.0)
        self.assertIn("jg", near)

        # 死亡敌方不累计消失时长
        missing2, _ = tracker.update(now=25.0, visible_positions={}, alive_map={"mid": False}, player_pos=(0.8, 0.8))
        self.assertNotIn("mid", missing2)

    def test_m3guo_default_entertainment_boss_schedule(self) -> None:
        engine = M3GuoRuleEngine({"mode": "entertainment"})
        # 12:05 提前提醒 12:30 第一波 BOSS
        ev1 = engine.evaluate(GameStateSnapshot(game="m3guo", timestamp=725.0, match_time_sec=725.0, phase=GamePhase.IN_GAME))
        boss1 = [e for e in ev1 if e.event == "boss_upcoming"]
        self.assertEqual(len(boss1), 1)
        self.assertEqual(boss1[0].data["boss_name"], "第一波BOSS")

        # 17:05 提前提醒 17:30 炎魔
        ev2 = engine.evaluate(GameStateSnapshot(game="m3guo", timestamp=1025.0, match_time_sec=1025.0, phase=GamePhase.IN_GAME))
        boss2 = [e for e in ev2 if e.event == "boss_upcoming"]
        self.assertEqual(len(boss2), 1)
        self.assertEqual(boss2[0].data["boss_name"], "炎魔")

    def test_m3guo_rules_gank_boss_tower_farm(self) -> None:
        engine = M3GuoRuleEngine({"gank_missing_sec": 8.0, "boss_warn_before_sec": 30, "tower_min_enemy_dead": 2})
        # 先建立基线帧：经济 1700，尚未跨过 1800 关键装阈值
        engine.evaluate(
            GameStateSnapshot(
                game="m3guo",
                timestamp=50.0,
                match_time_sec=10.0,
                phase=GamePhase.IN_GAME,
                gold=1700,
            )
        )

        s1 = GameStateSnapshot(
            game="m3guo",
            timestamp=100.0,
            match_time_sec=725.0,  # 距离 12:30 (750s) 第一波 BOSS 刷新 25 秒
            phase=GamePhase.IN_GAME,
            player_hero="关羽",
            lane_enemy_hero="司马懿",
            is_overextended=True,
            missing_enemies={"司马懿": 9.5},
            enemies_alive=3,
            hp_ratio=0.8,
            gold=1850,
        )
        names = {e.event for e in engine.evaluate(s1)}
        self.assertIn("gank_warning", names)
        self.assertIn("boss_upcoming", names)
        self.assertIn("push_tower_window", names)
        self.assertIn("lane_opening_tip", names)
        self.assertIn("farm_item_ready", names)

    def test_gank_warning_fires_once_per_disappearance(self) -> None:
        engine = M3GuoRuleEngine({"gank_missing_sec": 8.0, "boss_warn_before_sec": 30})

        def snap(ts: float, missing: dict[str, float]) -> GameStateSnapshot:
            return GameStateSnapshot(
                game="m3guo",
                timestamp=ts,
                match_time_sec=300.0,
                phase=GamePhase.IN_GAME,
                is_alive=True,
                is_overextended=True,
                missing_enemies=missing,
                hp_ratio=0.8,
            )

        first = [e for e in engine.evaluate(snap(10.0, {"对面3号": 9.0})) if e.event == "gank_warning"]
        self.assertEqual(len(first), 1)
        # 同一敌人持续失踪：即使超过冷却时间也不重复预警
        again = [e for e in engine.evaluate(snap(35.0, {"对面3号": 34.0})) if e.event == "gank_warning"]
        self.assertEqual(again, [])
        # 敌人重新出现在小地图（失踪计时清零）后再次消失，才允许重新预警
        engine.evaluate(snap(40.0, {"对面3号": 0.5}))
        third = [e for e in engine.evaluate(snap(55.0, {"对面3号": 12.0})) if e.event == "gank_warning"]
        self.assertEqual(len(third), 1)

    def test_rules_no_spurious_events_when_starting_midgame(self) -> None:
        engine = M3GuoRuleEngine({"mode": "entertainment"})
        first = engine.evaluate(
            GameStateSnapshot(
                game="m3guo",
                timestamp=1.0,
                match_time_sec=400.0,
                phase=GamePhase.IN_GAME,
                kills=12,
                deaths=1,
                assists=1,
                gold=2500,
            )
        )
        names = {e.event for e in first}
        self.assertNotIn("player_kill", names)
        self.assertNotIn("player_death", names)
        self.assertNotIn("farm_item_ready", names)
        # 之后真实变化才触发
        second = engine.evaluate(
            GameStateSnapshot(
                game="m3guo",
                timestamp=3.0,
                match_time_sec=402.0,
                phase=GamePhase.IN_GAME,
                kills=13,
                deaths=1,
                assists=1,
                gold=2900,
            )
        )
        names2 = {e.event for e in second}
        self.assertIn("player_kill", names2)
        self.assertIn("farm_item_ready", names2)

    def test_ocr_parsers(self) -> None:
        self.assertEqual(parse_match_clock("12:34"), 754.0)
        self.assertEqual(parse_match_clock("01·49"), 109.0)
        self.assertEqual(parse_kda("5 / 2 / 7"), (5, 2, 7))
        self.assertEqual(parse_kda("0 0 0"), (0, 0, 0))
        self.assertEqual(parse_kda("12 3 4"), (12, 3, 4))
        self.assertIsNone(parse_kda("0"))
        self.assertEqual(parse_gold("2,450"), 2450)
        self.assertEqual(parse_hp("517/517"), (517, 517))
        self.assertEqual(parse_hp("505 643"), (505, 643))
        self.assertIsNone(parse_hp("无血量"))
        self.assertEqual(parse_team_kills("8/60"), 8)
        self.assertEqual(parse_team_kills("我方 23 / 60"), 23)
        self.assertIsNone(parse_team_kills("无"))

    def test_stabilize_kda_ignores_ocr_flicker(self) -> None:
        cur, pending = stabilize_kda((16, 1, 3), None, (16, 1, 3))
        self.assertEqual(cur, (16, 1, 3))
        self.assertIsNone(pending)
        # 漏读回退（16 被读成 10）必须被拒绝，避免击杀事件重复触发
        cur, pending = stabilize_kda((16, 1, 3), None, (10, 1, 3))
        self.assertEqual(cur, (16, 1, 3))
        self.assertIsNone(pending)
        # 正常 +1 击杀立即采纳
        cur, pending = stabilize_kda((16, 1, 3), None, (17, 1, 3))
        self.assertEqual(cur, (17, 1, 3))
        self.assertIsNone(pending)
        # 大幅跳变需连续两次一致才采纳
        cur, pending = stabilize_kda((17, 1, 3), None, (27, 1, 3))
        self.assertEqual(cur, (17, 1, 3))
        self.assertEqual(pending, (27, 1, 3))
        cur, pending = stabilize_kda(cur, pending, (27, 1, 3))
        self.assertEqual(cur, (27, 1, 3))
        self.assertIsNone(pending)

    def test_firstperson_profile_has_required_regions(self) -> None:
        profiles = list_roi_profiles()
        self.assertIn("firstperson_2560x1440", profiles)
        regions = load_roi_profile("firstperson_2560x1440")
        for key in ("clock", "kda", "gold", "hp_bar", "minimap"):
            self.assertIn(key, regions)
        self.assertIn("fill_x0", regions["hp_bar"])
        self.assertIn("fill_x1", regions["hp_bar"])

    def _synthetic_minimap(self, placements: list[tuple[str, int, int]]) -> "object":
        """在纯色底上画若干「圆形英雄头像 + 红色外环」，模拟小地图局部。

        placements: [(英雄名, cx, cy), ...]，后者覆盖先画的（模拟站位重叠）。
        """
        import cv2
        import json
        import numpy as np
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        manifest = json.loads((root / "adapters" / "m3guo" / "hero_icons.json").read_text(encoding="utf-8"))
        id_by_name = {h["name"]: h["id"] for h in manifest["heroes"]}
        img = np.full((334, 342, 3), 45, dtype=np.uint8)
        for name, cx, cy in placements:
            path = root / "adapters" / "m3guo" / "hero_icons" / f"{id_by_name[name]}.jpg"
            avatar = cv2.imread(str(path))
            if avatar is None:
                self.skipTest(f"缺少英雄头像模板: {name}")
            avatar = cv2.resize(avatar, (21, 21), interpolation=cv2.INTER_AREA)
            mask = np.zeros((21, 21), np.uint8)
            cv2.circle(mask, (10, 10), 10, 255, -1)
            roi = img[cy - 10 : cy + 11, cx - 10 : cx + 11]
            m3 = mask[:, :, None] / 255.0
            img[cy - 10 : cy + 11, cx - 10 : cx + 11] = (avatar * m3 + roi * (1 - m3)).astype(np.uint8)
            cv2.circle(img, (cx, cy), 14, (0, 0, 240), 2)
        return img

    def test_sqlite_kb_and_memory_usable_from_worker_thread(self) -> None:
        # 语音识别回调在后台线程里检索攻略、读玩家画像，SQLite 不能因线程限制报错
        import threading

        kb = StrategyKnowledgeBase(":memory:")
        mem = MemoryStore(":memory:")
        result: dict[str, object] = {}

        def worker() -> None:
            try:
                result["hints"] = kb.search_query("m3guo", "炎魔怎么抢")
                result["ctx"] = mem.build_player_context()
                mem.save_match(
                    MatchRecord(
                        hero="孔融",
                        kills=1,
                        deaths=0,
                        assists=2,
                        result="unknown",
                        gank_warnings=1,
                        summary="测试",
                    )
                )
                result["recent"] = len(mem.recent_matches())
            except Exception as exc:  # pragma: no cover - 回归保护
                result["err"] = exc

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=5)
        self.assertNotIn("err", result)
        self.assertTrue(result.get("hints"))
        self.assertEqual(result.get("recent"), 1)
        kb.close()
        mem.close()

    def test_hero_avatar_matcher_recognizes_minimap_icon(self) -> None:
        from adapters.m3guo.hero_matcher import get_matcher

        if not get_matcher().available:
            self.skipTest("英雄头像模板库为空（先运行 tools/fetch_hero_icons.py）")
        img = self._synthetic_minimap([("赵统", 100, 120)])
        markers = detect_enemy_details(img, {"x": 0, "y": 0, "w": 1, "h": 1})
        self.assertEqual(len(markers), 1)
        self.assertEqual(markers[0].hero, "赵统")
        self.assertAlmostEqual(markers[0].x, 100 / 342, delta=0.01)
        self.assertGreater(markers[0].hero_score, 0.55)

    def test_overlap_ring_detection_splits_two_enemies(self) -> None:
        from adapters.m3guo.hero_matcher import get_matcher

        if not get_matcher().available:
            self.skipTest("英雄头像模板库为空")
        img = self._synthetic_minimap([("赵统", 100, 120), ("刘表", 108, 118)])
        markers = detect_enemy_details(img, {"x": 0, "y": 0, "w": 1, "h": 1})
        self.assertEqual(len(markers), 2)
        xs = sorted(round(m.x * 342) for m in markers)
        ys = sorted(round(m.y * 334) for m in markers)
        self.assertLessEqual(abs(xs[0] - 99), 2)
        self.assertLessEqual(abs(xs[1] - 108), 2)
        self.assertLessEqual(abs(ys[0] - 118), 2)
        self.assertLessEqual(abs(ys[1] - 120), 2)

    def test_tracker_uses_hero_labels_for_announcements(self) -> None:
        tracker = MinimapEnemyTracker(enemy_ids=["e1", "e2"], danger_zone_radius=0.2, respawn_sec=20.0)
        missing, danger = tracker.update(
            0.0,
            [(0.2, 0.2)],
            player_pos=(0.25, 0.22),
            enemy_labels=["对面赵统"],
        )
        self.assertEqual(danger, ["对面赵统"])
        self.assertEqual(missing, {})
        # 该轨迹消失 5 秒后，失踪计时用英雄名播报
        missing, _ = tracker.update(5.0, [], player_pos=(0.25, 0.22), enemy_labels=[])
        self.assertIn("对面赵统", missing)
        self.assertAlmostEqual(missing["对面赵统"], 5.0, delta=0.01)

    def test_tracker_dedupes_same_hero_label_across_tracks(self) -> None:
        tracker = MinimapEnemyTracker(enemy_ids=["e1", "e2"], danger_zone_radius=0.2, respawn_sec=20.0)
        # 同一帧两个红圈都被识别成赵统：只保留匹配分高的那条，另一条回退为点位编号
        tracker.update(
            0.0,
            [(0.2, 0.2), (0.5, 0.5)],
            player_pos=(0.9, 0.9),
            enemy_labels=["对面赵统", "对面赵统"],
            enemy_scores=[0.61, 0.88],
        )
        self.assertEqual(tracker.display_name("e2"), "对面赵统")
        self.assertEqual(tracker.display_name("e1"), "e1")
        # 两条轨迹都消失后，失踪播报名里只出现一次英雄名，不会出现「赵统1/赵统2」
        missing, _ = tracker.update(10.0, [], player_pos=(0.9, 0.9), enemy_labels=[])
        self.assertIn("对面赵统", missing)
        self.assertIn("e1", missing)
        self.assertNotIn("对面赵统1", missing)
        self.assertNotIn("对面赵统2", missing)

    def test_minimap_enemy_tracker_missing_danger_and_kill(self) -> None:
        tracker = MinimapEnemyTracker(
            enemy_ids=["e1", "e2", "e3"],
            danger_zone_radius=0.2,
            respawn_sec=20.0,
        )
        # t=0：e1、e2 可见，e1 贴近玩家
        missing, danger = tracker.update(0.0, [(0.2, 0.2), (0.5, 0.5)], player_pos=(0.25, 0.22))
        self.assertEqual(missing, {})
        self.assertEqual(danger, ["e1"])

        # t=3：只剩一个红圈靠近玩家 -> 关联到 e1，e2 消失 3 秒
        missing, danger = tracker.update(3.0, [(0.3, 0.3)], player_pos=(0.32, 0.3), team_kills=0)
        self.assertEqual(danger, ["e1"])
        self.assertAlmostEqual(missing["e2"], 3.0, delta=0.01)

        # t=12：e2 已消失 12 秒（超过 8 秒防抓阈值）
        missing, _ = tracker.update(12.0, [(0.3, 0.3)], player_pos=(0.32, 0.3), team_kills=0)
        self.assertGreaterEqual(missing["e2"], 8.0)

        # t=12 团队击杀 +1：最近消失的 e2 视为阵亡，不再计入失踪，存活人数 2
        missing, _ = tracker.update(12.0, [(0.3, 0.3)], player_pos=(0.32, 0.3), team_kills=1)
        self.assertNotIn("e2", missing)
        self.assertEqual(tracker.alive_count(12.0), 2)

        # 复活时间到期后恢复存活，失踪计时重新开始
        missing, _ = tracker.update(33.0, [(0.3, 0.3)], player_pos=(0.32, 0.3), team_kills=1)
        self.assertEqual(tracker.alive_count(33.0), 3)
        self.assertAlmostEqual(missing.get("e2", 0.0), 0.0, delta=0.5)

    def test_minimap_marker_detection_synthetic(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("需要 opencv/numpy")
        img = np.full((334, 342, 3), 40, dtype=np.uint8)
        # 敌方英雄：红色圆环 + 灰蓝色头像
        cv2.circle(img, (100, 120), 14, (0, 0, 230), 3)
        cv2.circle(img, (100, 120), 10, (60, 90, 120), -1)
        # 干扰：类似防御塔的实心红色菱形/圆点，不应被误判为红环
        cv2.circle(img, (250, 80), 7, (0, 0, 220), -1)
        cv2.circle(img, (260, 90), 6, (0, 0, 220), -1)
        region = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
        found = detect_enemy_markers(img, region)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0][0], 100 / 342, places=2)
        self.assertAlmostEqual(found[0][1], 120 / 334, places=2)

        # 白色视野框 -> 玩家位置取框中心
        cv2.rectangle(img, (150, 180), (185, 205), (255, 255, 255), 2)
        pos = detect_player_marker(img, region)
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], (150 + 185) / 2 / 342, places=2)
        self.assertAlmostEqual(pos[1], (180 + 205) / 2 / 334, places=2)

    def test_measure_hp_bar_ratio_with_synthetic_frame(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("需要 opencv/numpy")
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        region = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, "fill_x0": 0.1, "fill_x1": 0.9}
        # 绿色血条从 x=20 填充到 x=100（满血区间 20..180），理论比例 0.5
        frame[40:60, 20:100] = (54, 170, 77)
        ratio = measure_bar_ratio(frame, region, "green")
        self.assertIsNotNone(ratio)
        self.assertAlmostEqual(ratio, 0.5, delta=0.02)
        # 没有血量条颜色时返回 None
        self.assertIsNone(measure_bar_ratio(np.zeros((100, 200, 3), dtype=np.uint8), region, "green"))

    def test_personas_and_death_streak(self) -> None:
        pm = PersonaManager(default_persona="bro")
        self.assertEqual(set(pm.available_ids()), {"bro", "coach", "companion"})

        death_streak = GameEvent(
            game="m3guo",
            event="player_death",
            priority=EventPriority.P3_EMOTION,
            data={"kills": 0, "deaths": 3, "death_streak": 3},
        )
        bro_out = pm.render_template(death_streak)
        self.assertEqual(bro_out.emotion, "comfort")
        self.assertIn("别上头", bro_out.text)

        pm.switch("coach")
        coach_out = pm.render_template(death_streak)
        self.assertIn("连续阵亡", coach_out.text)

    def test_sqlite_rag_search(self) -> None:
        kb = StrategyKnowledgeBase()
        try:
            hits = kb.search("m3guo", "炎魔")
            self.assertGreaterEqual(len(hits), 1)
            hits_item = kb.search("m3guo", "跳石")
            self.assertGreaterEqual(len(hits_item), 1)
            natural_hits = kb.search_query("m3guo", "我现在出跳石还是红甲好")
            self.assertGreaterEqual(len(natural_hits), 1)
            self.assertIn("跳石", natural_hits[0])
        finally:
            kb.close()

    def test_free_qa_fallback_with_rag(self) -> None:
        pm = PersonaManager(default_persona="coach")
        llm = FastLlmClient({"enabled": False}, pm)
        kb = StrategyKnowledgeBase()
        try:
            hints = kb.search_query("m3guo", "炎魔怎么抢")
            out = llm.answer_question("炎魔怎么抢", strategy_hints=hints)
            self.assertFalse(out.used_llm)
            self.assertIn("炎魔", out.text)
            self.assertTrue(out.text.startswith("建议："))
        finally:
            kb.close()

    def test_memory_store_and_post_game_summary(self) -> None:
        store = MemoryStore()
        try:
            rec, out = build_post_game_summary("bro", "关羽", 6, 2, 5, gank_warnings=3, boss_alerts=2, result="win")
            store.save_match(rec)
            self.assertIn("关羽", out.text)
            ctx = store.build_player_context()
            self.assertIn("1 胜 0 负", ctx)
            self.assertIn("关羽", ctx)
        finally:
            store.close()

    def test_vtuber_bridge_window_mode(self) -> None:
        bridge = VtuberBridgeClient(enabled=False)
        m1 = bridge.sync_phase(GamePhase.IN_GAME)
        self.assertEqual(m1.payload["mode"], "in_game_minimal")
        self.assertTrue(m1.payload["click_through"])
        m2 = bridge.sync_phase(GamePhase.POST_GAME)
        self.assertEqual(m2.payload["mode"], "desktop_companion")
        self.assertFalse(m2.payload["click_through"])

    def test_dashscope_tts_and_persona_voice(self) -> None:
        pm = PersonaManager(default_persona="bro")
        self.assertEqual(pm.current.voice, "Dylan")
        pm.switch("coach")
        self.assertEqual(pm.current.voice, "Ethan")
        pm.switch("companion")
        self.assertEqual(pm.current.voice, "Cherry")

        ev = GameEvent(game="m3guo", event="player_kill", priority=EventPriority.P3_EMOTION)
        out = pm.render_template(ev)
        tts = TtsClient(backend="dashscope_http", play_audio=False, api_key="")
        channel = tts.speak(out, voice_name=pm.current.voice)
        self.assertEqual(channel, "dashscope_http")
        self.assertEqual(tts.synth_count, 1)

    def test_hero_knowledge_rag_search(self) -> None:
        kb = StrategyKnowledgeBase()
        try:
            hits_yj = kb.search_query("m3guo", "于禁怎么玩")
            self.assertGreaterEqual(len(hits_yj), 1)
            self.assertIn("于禁", hits_yj[0])
            hits_py = kb.search_query("m3guo", "蒲元节奏")
            self.assertGreaterEqual(len(hits_py), 1)
            self.assertIn("蒲元", hits_py[0])
            hits_jg = kb.search_query("m3guo", "打野位出什么装备")
            self.assertGreaterEqual(len(hits_jg), 1)
            self.assertIn("猎空爪", hits_jg[0])
            hits_bear = kb.search_query("m3guo", "熊王黑墨怎么打")
            self.assertGreaterEqual(len(hits_bear), 1)
            self.assertIn("打断", hits_bear[0])
        finally:
            kb.close()

    def test_vad_energy_and_interrupt(self) -> None:
        import struct

        silent = struct.pack("<160h", *([0] * 160))
        loud = struct.pack("<160h", *([6000] * 160))
        self.assertEqual(compute_pcm_rms(silent), 0.0)
        self.assertFalse(is_speech_active(silent))
        self.assertTrue(is_speech_active(loud))

        interrupted = []
        vad = VoiceInputController(on_interrupt=lambda: interrupted.append(True), silence_frames_to_end=2)
        self.assertEqual(vad.feed_pcm_frame(silent), "idle")
        self.assertEqual(vad.feed_pcm_frame(loud), "speech_start")
        self.assertEqual(len(interrupted), 1)
        self.assertEqual(vad.feed_pcm_frame(loud), "speaking")
        self.assertEqual(vad.feed_pcm_frame(silent), "speaking")
        self.assertEqual(vad.feed_pcm_frame(silent), "speech_end")

    def test_vtuber_bridge_persona_sync(self) -> None:
        bridge = VtuberBridgeClient(enabled=False, protocol_mode="open_llm_vtuber")
        self.assertFalse(bridge.connect())
        msg = bridge.sync_persona("coach", "冷静教练", "Ethan")
        self.assertEqual(msg.type, "persona_change")
        self.assertEqual(msg.payload["id"], "coach")

        # 验证官方 Open-LLM-VTuber /client-ws 协议格式
        speak_msg = bridge.push_speech(
            PersonaManager(default_persona="bro").render_template(
                GameEvent(game="m3guo", event="player_kill", priority=EventPriority.P3_EMOTION)
            )
        )
        self.assertEqual(speak_msg.wire["type"], "text-input")
        self.assertIn("text", speak_msg.wire)
        int_msg = bridge.push_interrupt()
        self.assertEqual(int_msg.wire["type"], "interrupt-signal")

        # 本地监听器（内置桌宠）即使在未连接外部 WebSocket 时也能收到全部桥接消息
        received: list[tuple[str, dict]] = []
        bridge.add_listener(lambda mtype, payload: received.append((mtype, dict(payload))))
        bridge.sync_persona("bro", "开黑老哥", "Dylan")
        bridge.push_speech(
            PersonaManager(default_persona="bro").render_template(
                GameEvent(game="m3guo", event="low_hp_retreat", priority=EventPriority.P0_EMERGENCY)
            )
        )
        bridge.push_interrupt()
        self.assertEqual([m[0] for m in received], ["persona_change", "speak", "interrupt"])
        self.assertEqual(received[1][1].get("priority"), 0)

    def test_windows_mic_and_pcm_to_wav(self) -> None:
        import struct

        # 30ms @ 16kHz = 480 samples
        silent = struct.pack("<480h", *([0] * 480))
        wav = pcm_to_wav_bytes(b"".join(_pseudo_speech_frames(2)), sample_rate=16000, channels=1)
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertIn(b"WAVE", wav[:16])

        asr = DashScopeAsrClient({"enabled": False})
        self.assertEqual(asr.transcribe_wav(wav), "")
        # qwen3-asr-flash 仅接受单条 user 消息 + 单个 input_audio 项，混入文本项会 400
        payload = DashScopeAsrClient({"enabled": True, "api_key": "test"})._build_payload(wav)
        self.assertEqual(payload["model"], "qwen3-asr-flash")
        self.assertEqual(len(payload["messages"]), 1)
        self.assertEqual(payload["messages"][0]["role"], "user")
        self.assertEqual(len(payload["messages"][0]["content"]), 1)
        self.assertEqual(payload["messages"][0]["content"][0]["type"], "input_audio")

        interrupted = []
        mic = WindowsMicListener(
            asr_client=asr,
            on_interrupt=lambda: interrupted.append(True),
            silence_frames_to_end=2,
            pre_roll_frames=2,
            min_speech_ms=250,
        )
        # 单帧 30ms 短噪音：连确认门槛都不到，不打断也不提交
        self.assertIsNone(mic.process_frame(_pseudo_speech_frames(1)[0]))
        self.assertEqual(interrupted, [])
        # 短促语音段（< 250ms）：确认后触发打断，但收尾时按短噪音丢弃
        for frame in _pseudo_speech_frames(8):
            self.assertIsNone(mic.process_frame(frame))
        self.assertEqual(len(interrupted), 1)
        self.assertIsNone(mic.process_frame(silent))
        self.assertIsNone(mic.process_frame(silent))
        self.assertEqual(mic.dropped_short_count, 1)
        self.assertEqual(mic.submitted_count, 0)

        # 足够长的有效语音（>= 250ms）应进入转写提交
        for _ in range(2):
            mic.process_frame(silent)
        for frame in _pseudo_speech_frames(14):
            mic.process_frame(frame)
        mic.process_frame(silent)
        mic.process_frame(silent)
        self.assertEqual(mic.submitted_count, 1)

    def test_vad_gate_rejects_background_music_and_noise(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("需要 numpy（可选依赖），纯标准库环境跳过")
        import struct

        asr = DashScopeAsrClient({"enabled": False})
        interrupted: list[bool] = []
        mic = WindowsMicListener(
            asr_client=asr,
            on_interrupt=lambda: interrupted.append(True),
            silence_frames_to_end=2,
            pre_roll_frames=2,
            min_speech_ms=250,
        )
        # 持续长音（BGM 垫乐/警报/提示音）：不确认开口、不打断播报、不提交
        for frame in _steady_tone_frames(40):
            self.assertIsNone(mic.process_frame(frame))
        # 宽带噪声（技能音效/电流声/镲片）：频带与谱平坦度不过关
        rng = np.random.default_rng(7)
        for _ in range(40):
            noise = rng.integers(-5000, 5000, 480).astype("<i2").tobytes()
            self.assertIsNone(mic.process_frame(noise))
        self.assertEqual(interrupted, [])
        self.assertEqual(mic.submitted_count, 0)
        self.assertEqual(mic.rejected_bg_count, 0)

        # 整段复核：合成人声通过，持续音/噪声不通过
        gate = SpeechGate()
        self.assertTrue(gate.accept_utterance(b"".join(_pseudo_speech_frames(15)), 16000))
        self.assertFalse(gate.accept_utterance(b"".join(_steady_tone_frames(15)), 16000))
        self.assertFalse(
            gate.accept_utterance(b"".join(rng.integers(-5000, 5000, 480).astype("<i2").tobytes() for _ in range(15)), 16000)
        )
        # 带门控的 VAD：持续音不会进入 speech_start
        states = []
        vad = VoiceInputController(gate=SpeechGate(), confirm_frames=6, silence_frames_to_end=2)
        for frame in _steady_tone_frames(20):
            states.append(vad.feed_pcm_frame(frame))
        self.assertNotIn("speech_start", states)
        # 合成人声连续 6 帧确认后开口
        states = [vad.feed_pcm_frame(frame) for frame in _pseudo_speech_frames(12)]
        self.assertIn("speech_start", states)

    def test_ptt_mode_only_records_while_key_held(self) -> None:
        import struct

        self.assertEqual(resolve_vk("F8"), 0x77)
        self.assertEqual(resolve_vk("RControl"), 0xA3)
        self.assertEqual(resolve_vk("mouse4"), 0x05)
        self.assertIsNone(resolve_vk("NOT_A_KEY"))

        silent = struct.pack("<480h", *([0] * 480))
        asr = DashScopeAsrClient({"enabled": False})
        interrupted: list[bool] = []
        pressed = {"on": False}
        mic = WindowsMicListener(
            asr_client=asr,
            on_interrupt=lambda: interrupted.append(True),
            silence_frames_to_end=2,
            pre_roll_frames=2,
            min_speech_ms=250,
            trigger_mode="ptt",
            ptt_check=lambda: pressed["on"],
        )
        # 未按键：即使麦克风里是清晰的"说话声"/BGM 也不打断、不录音
        for frame in _pseudo_speech_frames(20):
            self.assertIsNone(mic.process_frame(frame))
        self.assertEqual(interrupted, [])
        self.assertEqual(mic.submitted_count, 0)

        # 按住说话键：触发一次打断，松开即收尾提交
        pressed["on"] = True
        for frame in _pseudo_speech_frames(12):
            self.assertIsNone(mic.process_frame(frame))
        self.assertEqual(len(interrupted), 1)
        pressed["on"] = False
        mic.process_frame(silent)
        self.assertEqual(mic.submitted_count, 1)

        # 按住但全程静音：视为误触，不送 ASR
        pressed["on"] = True
        for _ in range(12):
            mic.process_frame(silent)
        pressed["on"] = False
        mic.process_frame(silent)
        self.assertEqual(mic.dropped_quiet_count, 1)
        self.assertEqual(mic.submitted_count, 1)

    def test_auto_calibrate_parse_and_profile_cache(self) -> None:
        from pathlib import Path
        import tempfile

        self.assertEqual(normalize_profile_key("革新模式", "1920x1080"), "innovation_1920x1080")
        self.assertEqual(normalize_profile_key("怀旧模式", "2560x1440"), "classic_2560x1440")
        self.assertIsNone(clamp_region({"x": 0.1, "y": 0.1, "w": 0, "h": 0}))
        clamped = clamp_region({"x": 0.9, "y": 0.9, "w": 0.5, "h": 0.5})
        self.assertEqual(clamped, {"x": 0.9, "y": 0.9, "w": 0.1, "h": 0.1})

        raw = """```json
        {"ui_mode":"革新模式","regions":{"minimap":{"x":0.01,"y":0.72,"w":0.16,"h":0.26},"clock":{"x":0.46,"y":0.0,"w":0.08,"h":0.04},"gold":{"x":0,"y":0,"w":0,"h":0}}}
        ```"""
        ui_mode, regions = parse_vlm_calibration_json(raw)
        self.assertEqual(ui_mode, "革新模式")
        self.assertIn("minimap", regions)
        self.assertIn("clock", regions)
        self.assertNotIn("gold", regions)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "profiles.json"
            save_roi_profile("innovation_1920x1080", regions, "test", path=p)
            self.assertIn("innovation_1920x1080", list_roi_profiles(path=p))
            loaded = load_roi_profile("innovation_1920x1080", path=p)
            self.assertEqual(loaded["minimap"], regions["minimap"])


    def test_persistent_memory_and_kb_storage(self) -> None:
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            mem_path = Path(tmp) / "data" / "memory.db"
            kb_path = Path(tmp) / "data" / "kb.db"

            store = MemoryStore(mem_path)
            try:
                rec, _ = build_post_game_summary("bro", "关羽", 6, 2, 5, gank_warnings=3, boss_alerts=2, result="win")
                store.save_match(rec)
            finally:
                store.close()

            reopened = MemoryStore(mem_path)
            try:
                ctx = reopened.build_player_context()
                self.assertIn("1 胜 0 负", ctx)
                self.assertIn("关羽", ctx)
            finally:
                reopened.close()

            kb = StrategyKnowledgeBase(kb_path)
            try:
                hits = kb.search_query("m3guo", "炎魔怎么抢")
                self.assertGreaterEqual(len(hits), 1)
            finally:
                kb.close()
            kb_reopened = StrategyKnowledgeBase(kb_path)
            try:
                self.assertGreaterEqual(len(kb_reopened.search_query("m3guo", "跳石还是红甲")), 1)
                count = kb_reopened._conn.execute("SELECT COUNT(*) FROM strategy_tips").fetchone()[0]
                # 默认知识 + 官方AI资料库 145 英雄 + 222 件装备 + 官方资讯 + DT26指南同步后是幂等的
                self.assertLess(count, 550)
                self.assertGreaterEqual(count, 380)
                kb_reopened._sync_ai_kb()
                again = kb_reopened._conn.execute("SELECT COUNT(*) FROM strategy_tips").fetchone()[0]
                self.assertEqual(count, again)  # 重复同步幂等
                # 官方资料库英雄资料可被自然语言提问检索到
                hero_hits = kb_reopened.search_query("m3guo", "曹操出装加点")
                self.assertTrue(any("曹操" in h and "加点顺序" in h for h in hero_hits))
            finally:
                kb_reopened.close()

    def test_auto_calibrate_env_key_and_asr_defaults(self) -> None:
        from core.config import AppConfig

        cfg = AppConfig()
        self.assertEqual(cfg.asr["model"], "qwen3-asr-flash")
        self.assertIn("memory_db", cfg.storage)
        self.assertIn("kb_db", cfg.storage)
        self.assertEqual(resolve_api_key(cfg, {"DASHSCOPE_API_KEY": "sk-from-env"}), "sk-from-env")
        cfg.llm["api_key"] = "sk-from-config"
        self.assertEqual(resolve_api_key(cfg, {"DASHSCOPE_API_KEY": "sk-from-env"}), "sk-from-config")

    def test_tts_audio_format_detection_and_runtime_prune(self) -> None:
        from pathlib import Path
        import tempfile
        import time

        self.assertEqual(detect_audio_ext(b"RIFF\x00\x00\x00\x00WAVEfmt ", "", ""), ".wav")
        self.assertEqual(detect_audio_ext(b"ID3\x04\x00\x00", "", ""), ".mp3")
        self.assertEqual(detect_audio_ext(b"\xff\xfb\x90\x00", "", ""), ".mp3")
        self.assertEqual(detect_audio_ext(b"OggS\x00\x02", "", ""), ".ogg")
        self.assertEqual(detect_audio_ext(b"xxxx", "audio/mpeg", "https://x/a"), ".mp3")
        self.assertEqual(detect_audio_ext(b"xxxx", "", "https://x/a.wav?sign=1"), ".wav")

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            for i in range(65):
                p = cache_dir / f"line_{i:02d}.wav"
                p.write_bytes(b"x")
                ts = time.time() - (65 - i)
                import os

                os.utime(p, (ts, ts))
            TtsClient._prune_runtime_cache(cache_dir, keep=60)
            remaining = sorted(cache_dir.glob("*.wav"))
            self.assertEqual(len(remaining), 60)
            self.assertFalse((cache_dir / "line_00.wav").exists())
            self.assertTrue((cache_dir / "line_64.wav").exists())

    def test_normalize_streaming_wav_header(self) -> None:
        # 百炼 TTS 返回的流式 WAV：RIFF/data 长度为 0x7FFFFFxx 占位大数，winsound 会静音
        import struct
        import tempfile
        import wave
        from pathlib import Path

        pcm = b"\x00\x00" * 2400  # 0.1 秒 24kHz 单声道 16bit
        bad = (
            b"RIFF" + struct.pack("<I", 0x7FFFFFBF) + b"WAVE"
            + b"fmt " + struct.pack("<I", 16) + struct.pack("<HHIIHH", 1, 1, 24000, 48000, 2, 16)
            + b"data" + struct.pack("<I", 0x7FFFFF9B) + pcm
        )
        fixed = normalize_wav_bytes(bad)
        self.assertEqual(struct.unpack("<I", fixed[4:8])[0], len(fixed) - 8)
        data_idx = fixed.find(b"data")
        self.assertEqual(struct.unpack("<I", fixed[data_idx + 4 : data_idx + 8])[0], len(pcm))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.wav"
            p.write_bytes(fixed)
            with wave.open(str(p), "rb") as w:
                self.assertEqual(w.getnframes(), 2400)
                self.assertAlmostEqual(w.getnframes() / w.getframerate(), 0.1, places=3)
        # 对正常 WAV 或缺头数据不改动
        self.assertEqual(normalize_wav_bytes(fixed), fixed)
        self.assertEqual(normalize_wav_bytes(b"ID3xxxx"), b"ID3xxxx")

    def test_bridge_reconnect_throttle(self) -> None:
        import time

        bridge = VtuberBridgeClient(
            enabled=True,
            ws_url="ws://127.0.0.1:1/client-ws",
            reconnect_interval_sec=30.0,
        )
        t0 = time.monotonic()
        self.assertFalse(bridge.connect())
        t1 = time.monotonic()
        self.assertFalse(bridge.connect())  # 节流窗口内不应再次阻塞重连
        t2 = time.monotonic()
        self.assertLess(t1 - t0, 3.5)
        self.assertLess(t2 - t1, 0.2)
        self.assertTrue(bridge.connected is False)
        bridge.disconnect()

    def test_match_presence_detects_game_end_and_new_match(self) -> None:
        # 大厅/结算：HUD 小字读不到 → 不处于对局
        self.assertFalse(update_match_presence(False, hud_hits=0, hud_age_sec=0.0))
        # 单次误读不足以开局，需连续命中
        self.assertFalse(update_match_presence(False, hud_hits=1, hud_age_sec=0.5))
        self.assertTrue(update_match_presence(False, hud_hits=2, hud_age_sec=0.5))
        # 对局中：HUD 新鲜度在宽限期内继续保持对局
        self.assertTrue(update_match_presence(True, hud_hits=10, hud_age_sec=5.5))
        # 离开对局超过宽限期（12s）→ 自动结束对局，停止一切播报
        self.assertTrue(update_match_presence(True, hud_hits=10, hud_age_sec=10.0))
        self.assertFalse(update_match_presence(True, hud_hits=10, hud_age_sec=12.5))
        # 下一局重新命中两次后可再次进入对局
        self.assertTrue(update_match_presence(False, hud_hits=2, hud_age_sec=0.1))

    def test_echo_guard_filters_self_loop_and_keeps_questions(self) -> None:
        self.assertTrue(is_filler_transcript("嗯。"))
        self.assertTrue(is_filler_transcript("哦"))
        self.assertFalse(is_filler_transcript("炎魔怎么抢"))
        self.assertTrue(is_echo_of("别愣着，快抢野怪", "别愣着，快抢野怪，别等别人抢了！"))
        self.assertTrue(is_echo_of("残血了赶紧撤", "残血了哥们，只剩 9%，赶紧撤！"))
        # 玩家真实提问不应被误过滤
        self.assertFalse(is_echo_of("炎魔怎么抢", "还有 30 秒刷炎魔了，提前带线占位置"))
        self.assertTrue(should_ignore_transcript("嗯。", []))
        self.assertTrue(should_ignore_transcript("小地图", ["这波先稳住补刀看小地图，等会儿有机会再上"]))
        self.assertFalse(should_ignore_transcript("炎魔怎么抢", ["还有 30 秒刷炎魔了，提前带线占位置"]))
        self.assertFalse(should_ignore_transcript("我现在该出什么装备", ["残血了哥们，只剩 9%，赶紧撤！"]))
        # 笑声/咳嗽/感叹等非提问拟声不应触发 AI 回答
        self.assertTrue(should_ignore_transcript("咳咳咳。", []))
        self.assertTrue(should_ignore_transcript("Ha ha ha.", []))
        self.assertTrue(should_ignore_transcript("Oh.", []))
        self.assertTrue(should_ignore_transcript("哈哈哈哈", []))
        self.assertTrue(should_ignore_transcript("Okay.", []))
        self.assertFalse(should_ignore_transcript("装备?", []))
        self.assertFalse(should_ignore_transcript("切换教练", []))

    def test_mic_muted_during_tts_playback(self) -> None:
        import struct

        # 30ms @ 16kHz = 480 samples
        silent = struct.pack("<480h", *([0] * 480))
        speech = _pseudo_speech_frames(16)
        asr = DashScopeAsrClient({"enabled": False})
        interrupted: list[bool] = []
        muted = {"on": True}
        mic = WindowsMicListener(
            asr_client=asr,
            on_interrupt=lambda: interrupted.append(True),
            silence_frames_to_end=2,
            pre_roll_frames=2,
            min_speech_ms=250,
            mute_check=lambda: muted["on"],
        )
        # AI 播报期间：即使麦克风收到清晰的说话声，也不触发打断、不产生语音段
        for frame in speech:
            mic.process_frame(frame)
        self.assertEqual(interrupted, [])
        self.assertEqual(mic.submitted_count, 0)
        self.assertEqual(mic.dropped_short_count, 0)
        # 播报结束后恢复正常监听，有效语音可提交
        muted["on"] = False
        mic.process_frame(silent)
        for frame in speech:
            mic.process_frame(frame)
        mic.process_frame(silent)
        mic.process_frame(silent)
        self.assertEqual(len(interrupted), 1)
        self.assertEqual(mic.submitted_count, 1)

    def test_tts_speaking_window_and_recent_texts(self) -> None:
        import time

        tts = TtsClient(backend="console", play_audio=False)
        self.assertFalse(tts.is_speaking())  # 不播音时永远不静音麦克风
        out = PersonaManager(default_persona="bro").render_template(
            GameEvent(game="m3guo", event="low_hp_retreat", priority=EventPriority.P0_EMERGENCY, data={"hp_pct": 9})
        )
        tts.speak(out)
        self.assertEqual(len(tts.recent_texts(8.0)), 1)
        # 模拟正在播放：3 秒内视为说话中，之后恢复收音
        tts.play_audio = True
        tts._speaking_until = time.monotonic() + 0.2
        self.assertTrue(tts.is_speaking())
        time.sleep(0.25)
        self.assertFalse(tts.is_speaking())
        # cancel_current 立即结束静音窗口
        tts._speaking_until = time.monotonic() + 30
        tts.cancel_current()
        self.assertFalse(tts.is_speaking())

    def test_p0_cache_variants_rotate(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "bro_low_hp_retreat.wav").write_bytes(b"x")
            (d / "bro_low_hp_retreat_v1.wav").write_bytes(b"x")
            (d / "bro_low_hp_retreat_v2.wav").write_bytes(b"x")
            tts = TtsClient(cache_dir=d)
            picked = [tts.find_cached_audio("bro_low_hp_retreat").name for _ in range(4)]
            self.assertEqual(
                picked,
                [
                    "bro_low_hp_retreat.wav",
                    "bro_low_hp_retreat_v1.wav",
                    "bro_low_hp_retreat_v2.wav",
                    "bro_low_hp_retreat.wav",
                ],
            )
            # 无缓存的普通事件仍返回 None
            self.assertIsNone(tts.find_cached_audio("bro_boss_upcoming"))

    def test_screen_state_classification(self) -> None:
        # 城镇大厅：真实 OCR 文本样例（含 开始匹配/房间列表/创建房间/玩家列表/商城 等）
        city_text = (
            "房间列表 110/180 21:18 所有地图 房间号 玩家列表 人物列表 "
            "创建房间 综合 开始 匹配 娱乐 三国无双 商城 仓库 社交 帮派 成就"
        )
        self.assertEqual(classify_screen_text(city_text), ScreenState.CITY)
        # 房间等待
        room_text = "等待其他玩家准备 全部准备 取消准备 开始游戏 离开房间 邀请好友"
        self.assertEqual(classify_screen_text(room_text), ScreenState.ROOM_WAIT)
        # 选择英雄
        hero_text = "请选择英雄 剩余 15 秒 随机选择 确定"
        self.assertEqual(classify_screen_text(hero_text), ScreenState.HERO_SELECT)
        # 结算
        result_text = "胜利 本局数据 评分 返回大厅 再来一局"
        self.assertEqual(classify_screen_text(result_text), ScreenState.RESULT)
        # 空白/无特征 → 未知
        self.assertEqual(classify_screen_text(""), ScreenState.UNKNOWN)
        self.assertEqual(classify_screen_text("555 666 888"), ScreenState.UNKNOWN)
        # 城镇里的"房间号"不能被误判成房间等待
        self.assertEqual(classify_screen_text("房间号 房间列表 开始匹配 商城"), ScreenState.CITY)
        # 真实房间界面 OCR 样例（1/1 房间：晚风的房间 / 平均战斗力 / 竞武模式 / 人数 1/5 匹配 返回）
        room_real_3x = (
            "01BU0493 Bet 晚风的房间 梁乐.三国无双 竞武横式 1w1s: 平均战斗力：12254 四配 返回"
        )
        self.assertEqual(classify_screen_text(room_real_3x), ScreenState.ROOM_WAIT)
        room_real_full = "01 BU0493 复制 晚风的房间 娱乐.三国无双 竞武模式 常规 匹配 110/180 人数：1/5 匹配 返回 平均战斗力：12254"
        self.assertEqual(classify_screen_text(room_real_full), ScreenState.ROOM_WAIT)
        # 仅房名 + 一个泛词（如城镇房间列表出现"xxx的房间"）不判为房间等待
        self.assertNotEqual(classify_screen_text("房间列表 开始匹配 晚风的房间 商城 玩家列表"), ScreenState.ROOM_WAIT)
        # 只有"人数"/"的房间"无房间按钮也不误判
        self.assertEqual(classify_screen_text("房间列表 所有地图 玩家列表 商城 人数"), ScreenState.CITY)

        # 状态稳定器：连续两次相同才切换；未知界面需要连续三次
        tracker = ScreenStateTracker(confirm_hits=2, unknown_confirm_hits=3)
        self.assertEqual(tracker.observe(ScreenState.CITY), ScreenState.UNKNOWN)
        self.assertEqual(tracker.observe(ScreenState.CITY), ScreenState.CITY)
        self.assertEqual(tracker.observe(ScreenState.ROOM_WAIT), ScreenState.CITY)
        self.assertEqual(tracker.observe(ScreenState.ROOM_WAIT), ScreenState.ROOM_WAIT)
        self.assertEqual(tracker.observe(ScreenState.UNKNOWN), ScreenState.ROOM_WAIT)
        self.assertEqual(tracker.observe(ScreenState.UNKNOWN), ScreenState.ROOM_WAIT)
        self.assertEqual(tracker.observe(ScreenState.UNKNOWN), ScreenState.UNKNOWN)
        # IN_GAME 支持立即切换（不用等两次确认）
        self.assertEqual(tracker.observe(ScreenState.IN_GAME, immediate=True), ScreenState.IN_GAME)

    def test_hud_evidence_requires_combined_fields(self) -> None:
        # 单个/两个易误读字段不足以判定进入对局（城镇顶部时钟 + 按钮文字等）
        self.assertFalse(hud_match_evidence(set()))
        self.assertFalse(hud_match_evidence({"gold"}))
        self.assertFalse(hud_match_evidence({"gold", "hero_name"}))
        self.assertFalse(hud_match_evidence({"clock", "gold"}))
        self.assertFalse(hud_match_evidence({"kda"}))
        # 对局 HUD 的可靠组合
        self.assertTrue(hud_match_evidence({"clock", "kda"}))
        self.assertTrue(hud_match_evidence({"kda", "gold"}))
        self.assertTrue(hud_match_evidence({"kda", "team_kills"}))
        self.assertTrue(hud_match_evidence({"clock", "gold", "hp_text"}))

    def test_adapter_screen_state_flow(self) -> None:
        import time as _time

        from adapters.m3guo.adapter import M3GuoAdapter

        adapter = M3GuoAdapter(roi_profile="firstperson_2560x1440", async_ocr=True)
        # 城镇画面：金币/英雄名碰巧读到，但没有 KDA/时钟组合 → 不进入对局
        now = _time.time()
        adapter._field_ok_ts = {"gold": now, "hero_name": now}
        adapter._update_match_state()
        self.assertFalse(adapter.in_match)
        self.assertEqual(adapter.screen_state, ScreenState.UNKNOWN)

        # 对局 HUD：clock + kda 同时新鲜 → 经过确认后进入对局
        adapter._field_ok_ts = {"clock": _time.time(), "kda": _time.time()}
        adapter._field_gen = 1
        adapter._evidence_hits = 1
        adapter._last_evidence_gen = -1
        self.assertTrue(adapter._update_match_state())
        self.assertTrue(adapter.in_match)
        self.assertEqual(adapter.screen_state, ScreenState.IN_GAME)
        self.assertIn("对局中", screen_label(adapter.screen_state))

        # 离开对局超过宽限期（12s）→ 退出对局，界面恢复为未知（等待下一次界面扫描）
        adapter._field_ok_ts = {}
        adapter._hud_ok_ts = _time.time() - 13.0
        self.assertFalse(adapter._update_match_state())
        self.assertFalse(adapter.in_match)

    def test_live_state_summary_mentions_interface_outside_match(self) -> None:
        from adapters.m3guo.screen_state import ScreenState as SS
        from adapters.m3guo.screen_state import ScreenStateTracker as ST
        from main import _live_state_summary

        class _FakeAdapter:
            in_match = False

            def __init__(self, state: SS) -> None:
                self._t = ST()
                self._t.observe(state)
                self._t.observe(state)

            @property
            def screen_label(self) -> str:
                return screen_label(self._t.state)

        summary = _live_state_summary(_FakeAdapter(SS.CITY), "玩家历史：0 场")
        self.assertIn("城镇大厅", summary)
        self.assertIn("不在对局中", summary)
        summary_room = _live_state_summary(_FakeAdapter(SS.HERO_SELECT))
        self.assertIn("选择英雄", summary_room)

        class _FakeInMatch(_FakeAdapter):
            in_match = True
            kda = (3, 1, 2)
            match_time_sec = 125.0
            player_hero = "关羽"
            gold = 1500

        summary_in = _live_state_summary(_FakeInMatch(SS.CITY))
        self.assertIn("对局中", summary_in)
        self.assertIn("关羽", summary_in)
        self.assertIn("02:05", summary_in)


    def test_real_screen_ocr_samples_hero_and_result(self) -> None:
        # 真实选人界面 OCR（1/3 缩略）：不能被“准备/玩家”误判成房间等待
        hero_text = (
            "娱乐，豆国无就 推荐英雄 全部英雄 换装特效 定位 法术扩出物理响出 禁用英雄 我方 敌方 "
            "交换 曹排阵营 位置 随机 试试？ 优势路空无一人可不行，要不我来 玩家 家 玩家 准备 【张辽】【黄忠】"
        )
        self.assertEqual(classify_screen_text(hero_text), ScreenState.HERO_SELECT)
        # 真实对局结算界面 OCR（1/3 缩略）：背景还残留房间的「人数：1/5 匹配 返回」，仍必须判为结算
        result_text = (
            "晚风的照网 吴国 21 43 魏国 图表 地面：娱乐三国无双 时间：18分19吨 晚风 本场战绩 166 梦*马超 "
            "击/0./助 采誉称号 金惊 装酱 互动 七阪 5/11/5 14573 英峰 击/伤/助 荣岩称号 徐壽否 6/5/9 B 15530 "
            "四配 人数：1/5 返回 本量收益： 关闭"
        )
        self.assertEqual(classify_screen_text(result_text), ScreenState.RESULT)

    def test_hero_select_state_summary_and_local_advice(self) -> None:
        from adapters.m3guo.hero_select import (
            HeroSelectState,
            build_local_draft_advice,
            knowledge_hints,
        )

        st = HeroSelectState(
            available=["许褚", "程昱", "蒲元", "孙尚香"],
            unknown_bright=2,
            locked_slots=2,
            bans_ally=["华佗"],
            bans_enemy=["孟获"],
            picks_ally=["", "", "", "", ""],
            picks_enemy=["", "", "", "", ""],
        )
        self.assertEqual(st.picked_ally, [])
        summary = st.state_summary()
        self.assertIn("选择英雄界面", summary)
        self.assertIn("许褚、程昱、蒲元、孙尚香", summary)
        self.assertIn("华佗", summary)
        self.assertIn("只能从", summary)
        # 本地兜底建议只能提到可选池里的英雄
        advice = build_local_draft_advice(st)
        self.assertTrue(any(n in advice for n in st.available))
        self.assertIn("优势路", advice)
        self.assertIn("核心", advice)  # 我方没人选核心 → 先补核心
        st.picks_ally = ["许褚", "", "", "", ""]
        advice2 = build_local_draft_advice(st)
        self.assertIn("核心", advice2)  # 许褚是前排/控制，仍缺核心
        self.assertTrue(any(n in advice2 for n in st.available))
        # 官方 AI 资料库摘要：定位/热度与热度榜前五
        summary_kb = st.state_summary()
        self.assertIn("热度", summary_kb)
        self.assertIn("可选英雄定位", summary_kb)
        # change_key 随禁用/选人变化
        k1 = st.change_key()
        st.bans_enemy.append("蒲元")
        self.assertNotEqual(k1, st.change_key())
        self.assertIsInstance(knowledge_hints(st), str)
        self.assertIn("许褚", knowledge_hints(st))
        self.assertIn("推荐", knowledge_hints(st))  # 官方推荐出装要点

    def test_ai_kb_data_and_draft_scoring(self) -> None:
        from adapters.m3guo import ai_kb

        self.assertTrue(ai_kb.has_data())
        kb = ai_kb.load_ai_kb()
        self.assertGreaterEqual(len(kb.get("heroes") or {}), 144)
        self.assertEqual(len(ai_kb.hot_list()), 20)
        # 每个英雄都有娱乐三国无双的分路推荐出装
        with_builds = [n for n, h in kb["heroes"].items() if (h.get("builds") or {}).get("DT26")]
        self.assertGreaterEqual(len(with_builds), 140)
        # 装备价格取自资料库
        self.assertEqual(ai_kb.item_price("水晶靴"), 1400)
        self.assertEqual(ai_kb.item_price("御魔*青钢枪"), 3800)
        # 定位→分路/伤害类型匹配（物理英雄不出法系套）
        b_pu = ai_kb.select_build("蒲元", role="adc")
        self.assertEqual(b_pu["lane"], "优势路")
        self.assertEqual(b_pu["damage"], "物理")
        b_cc = ai_kb.select_build("曹操", role="mage")
        self.assertEqual(b_cc["damage"], "法术")
        b_xc = ai_kb.select_build("许褚", role="tank")
        self.assertEqual(b_xc["damage"], "生存")
        # 选人打分：只推荐 available 里的，缺核心时热度高者优先
        picks = ai_kb.recommend_draft_picks(["小乔", "庞德", "程昱"], ["许褚"], [])
        names = [p[0] for p in picks]
        self.assertEqual(set(names) <= {"小乔", "庞德", "程昱"}, True)
        self.assertEqual(names[0], "庞德")  # 庞德=核心 + 热度榜第一
        # 对面多控制 → 带生存的英雄加分
        picks2 = ai_kb.recommend_draft_picks(["小乔", "庞德"], [], ["曹操", "司马懿", "张飞"])
        self.assertEqual(picks2[0][0], "庞德")
        # 一句话建议：只提可选池里的英雄
        line, _ = ai_kb.draft_pick_line(["小乔", "庞德", "程昱"], [], [])
        self.assertIn("庞德", line)
        self.assertTrue(("核心" in line) or ("优势路" in line))
        # 不认识的英雄优雅降级
        self.assertIsNone(ai_kb.select_build("不存在的英雄"))
        self.assertEqual(ai_kb.recommend_draft_picks([], []), [])

    def test_draft_recommend_only_uses_available_heroes(self) -> None:
        from adapters.m3guo.hero_select import HeroSelectState

        pm = PersonaManager(default_persona="bro")
        llm = FastLlmClient({"enabled": True, "api_key": "test-key"}, pm)
        st = HeroSelectState(
            available=["蒲元", "孙尚香"],
            bans_enemy=["孟获"],
            picks_enemy=["关羽", "", "", "", ""],
            picks_ally=["", "", "", "", ""],
        )
        seen_prompts: list[str] = []

        def fake_chat(system_prompt, user_prompt, max_tokens, temperature):
            seen_prompts.append(user_prompt)
            return '{"pick": "蒲元", "alt": "孙尚香", "reason": "补优势路核心，中后期能接管"}'

        llm._chat_completion = fake_chat  # type: ignore[method-assign]
        out = llm.recommend_draft(st.state_summary(), st.available, fallback_text="兜底", knowledge_text="")
        self.assertTrue(out.used_llm)
        self.assertIn("蒲元", out.text)
        self.assertIn("孙尚香", out.text)
        self.assertTrue(any("只能从这里选" in p for p in seen_prompts))

        # 模型推荐了不在可选池的英雄（暗掉/被禁/已被选）→ 拒绝并回退本地建议
        llm._chat_completion = lambda *a, **k: '{"pick": "关羽", "alt": "华佗", "reason": "乱推荐"}'  # type: ignore[method-assign]
        out2 = llm.recommend_draft(st.state_summary(), st.available, fallback_text="兜底建议", knowledge_text="")
        self.assertFalse(out2.used_llm)
        self.assertEqual(out2.text, "兜底建议")

        # 可选池为空 / LLM 未启用 → 直接回退
        llm._chat_completion = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应调用"))  # type: ignore[method-assign]
        out3 = llm.recommend_draft(st.state_summary(), [], fallback_text="没人可选", knowledge_text="")
        self.assertEqual(out3.text, "没人可选")

    def test_item_advice_transition_vs_full_and_counters(self) -> None:
        from adapters.m3guo.item_advisor import ItemAdvisor, hero_role
        from adapters.m3guo import ai_kb

        az = ItemAdvisor()
        # 未指定英雄/不在资料库 → 走旧规则兜底：对面法系多金币少 → 按真实配方力量战斧过渡，目标御魔*青钢枪
        low = az.advise(
            gold=900,
            hero="",
            enemy_heroes=["诸葛亮", "司马懿", "张昭"],
            kills=1,
            deaths=0,
            assists=1,
            match_time_sec=300,
        )
        self.assertEqual(low.target_item, "御魔*青钢枪")
        self.assertEqual(low.buy_item, "力量战斧")
        self.assertFalse(low.is_full_item)
        self.assertFalse(low.affordable)
        self.assertIsNone(low.extra.get("source"))

        # 资料库分支：蒲元（官方优势路物理套）金币少 → 过渡鞋；金币刚好够首件 → 直接完整装
        build_pu = ai_kb.select_build("蒲元", role=hero_role("蒲元"))
        self.assertIsNotNone(build_pu)
        first_item = build_pu["items"][0]
        low2 = az.advise(
            gold=900,
            hero="蒲元",
            enemy_heroes=["诸葛亮", "司马懿", "张昭"],
            kills=1,
            deaths=0,
            assists=1,
            match_time_sec=300,
        )
        self.assertEqual(low2.extra.get("source"), "ai_kb")
        self.assertEqual(low2.target_item, first_item)
        self.assertFalse(low2.is_full_item)
        self.assertTrue(low2.affordable)
        self.assertIn("过渡", low2.advice_text)
        self.assertIn("官方推荐", low2.advice_text)
        full2 = az.advise(gold=ai_kb.item_price(first_item), hero="蒲元", enemy_heroes=[], match_time_sec=300)
        self.assertTrue(full2.is_full_item)
        self.assertEqual(full2.buy_item, first_item)
        self.assertIn("直接出" + first_item, full2.advice_text)

        # 金币多 + 顺风：直接出套装里买得起的最贵完整装，并体现对面物理爆发克制提前
        phys = az.advise(
            gold=7500,
            hero="黄忠",
            enemy_heroes=["于禁", "马超", "吕布", "张辽"],
            kills=6,
            deaths=1,
            assists=4,
            match_time_sec=720,
        )
        self.assertEqual(phys.situation, "顺风")
        self.assertEqual(phys.extra.get("source"), "ai_kb")
        self.assertTrue(phys.is_full_item)
        self.assertTrue(phys.affordable)
        self.assertGreater(phys.buy_cost, 3000)
        # 黄忠纯输出套装里没有防御装 → 不硬改官方出装，但给出“对面物理多可补防御装”的提醒
        self.assertTrue(phys.extra.get("tips"))
        self.assertIn("对面物理爆发多", phys.target_reason)
        self.assertIn("对面物理爆发多", phys.advice_text)

        # 法系/控制多：官方套里提前魔抗免控装
        cc = az.advise(gold=5200, hero="曹操", enemy_heroes=["诸葛亮", "司马懿", "张昭"], match_time_sec=300)
        self.assertEqual(cc.extra.get("source"), "ai_kb")
        self.assertTrue(cc.extra.get("promoted"))
        self.assertIn("对面法系/控制多", cc.target_reason)

        # 对面肉盾多 + 物理位：提前破甲装
        tanky = az.advise(gold=4200, hero="马超", enemy_heroes=["许褚", "典韦", "孟获"], match_time_sec=420)
        self.assertEqual(tanky.extra.get("source"), "ai_kb")
        self.assertIn("对面肉盾多", tanky.target_reason)

        # 已出首件水晶靴后临近下一件落雷神杖(4700)只差 500 金 → 攒着直接出，不乱买小件
        near = az.advise(
            gold=4200, hero="曹操", enemy_heroes=[], kills=2, deaths=0, assists=3,
            match_time_sec=300, owned_items=["水晶靴"],
        )
        self.assertFalse(near.is_full_item)
        self.assertFalse(near.affordable)
        self.assertEqual(near.buy_item, near.target_item)
        self.assertIn("攒着直接出", near.advice_text)

        # 未识别到敌方英雄也能给默认官方套装；summary 含金币/目标/当前该买/官方推荐
        default = az.advise(gold=1200, hero="关羽", enemy_heroes=[], match_time_sec=240)
        self.assertTrue(default.target_item)
        self.assertIn("金币1200", default.summary)
        self.assertIn(default.buy_item, default.summary)
        self.assertIn("官方推荐出装", default.summary)
        self.assertEqual(default.extra.get("source"), "ai_kb")

    def test_item_advice_rule_event_flow(self) -> None:
        engine = M3GuoRuleEngine({"mode": "entertainment"})
        # 基线帧（不播报）
        base = engine.evaluate(
            GameStateSnapshot(
                game="m3guo",
                timestamp=1.0,
                match_time_sec=120.0,
                phase=GamePhase.IN_GAME,
                player_hero="蒲元",
                gold=500,
                kills=0,
                deaths=0,
            )
        )
        self.assertNotIn("item_advice", {e.event for e in base})

        # 对面法系英雄出现且金币够过渡装 → 给具体出装建议
        s1 = GameStateSnapshot(
            game="m3guo",
            timestamp=5.0,
            match_time_sec=140.0,
            phase=GamePhase.IN_GAME,
            player_hero="蒲元",
            gold=900,
            kills=1,
            enemy_heroes=["诸葛亮", "司马懿"],
        )
        ev1 = [e for e in engine.evaluate(s1) if e.event == "item_advice"]
        self.assertEqual(len(ev1), 1)
        # 官方推荐出装（蒲元优势路物理套）：900 金先出过渡鞋，目标是首件水晶靴
        self.assertEqual(ev1[0].data["target_item"], "水晶靴")
        self.assertEqual(ev1[0].data["buy_item"], "速度之靴")
        self.assertEqual(ev1[0].data["source"], "ai_kb")
        self.assertIn("过渡", ev1[0].data["advice_text"])
        # 同一推荐（金币涨但还买同一件过渡装）不重复刷
        s1b = GameStateSnapshot(
            game="m3guo",
            timestamp=7.0,
            match_time_sec=142.0,
            phase=GamePhase.IN_GAME,
            player_hero="蒲元",
            gold=1000,
            kills=1,
            enemy_heroes=["诸葛亮", "司马懿"],
        )
        self.assertEqual([e for e in engine.evaluate(s1b) if e.event == "item_advice"], [])
        # 金币掉下去（刚买完装备）也不重复播报过渡装
        s_drop = GameStateSnapshot(
            game="m3guo",
            timestamp=9.0,
            match_time_sec=145.0,
            phase=GamePhase.IN_GAME,
            player_hero="蒲元",
            gold=100,
            kills=1,
            enemy_heroes=["诸葛亮", "司马懿"],
        )
        self.assertEqual(
            [e for e in engine.evaluate(s_drop) if e.event in {"item_advice", "farm_item_ready"}],
            [],
        )

        # 金币攒够且未买首件：严格按推荐顺位提示先出首件完整装（水晶靴）
        s2 = GameStateSnapshot(
            game="m3guo",
            timestamp=12.0,
            match_time_sec=160.0,
            phase=GamePhase.IN_GAME,
            player_hero="蒲元",
            gold=6000,
            kills=1,
            enemy_heroes=["诸葛亮", "司马懿"],
        )
        ev2 = [e for e in engine.evaluate(s2) if e.event == "farm_item_ready"]
        self.assertEqual(len(ev2), 1)
        self.assertTrue(ev2[0].data["is_full_item"])
        self.assertIn("直接出水晶靴", ev2[0].data["advice_text"])
        # 人设模板可用 advice_text 渲染
        pm = PersonaManager(default_persona="bro")
        self.assertIn("直接出水晶靴", pm.render_template(ev2[0]).text)

    def test_adapter_enemy_heroes_and_live_state_summary(self) -> None:
        from adapters.m3guo.adapter import M3GuoAdapter
        from main import _live_state_summary

        adapter = M3GuoAdapter(roi_profile="firstperson_2560x1440", async_ocr=True)
        adapter.note_enemy_heroes(["诸葛亮", "对面司马懿", "对面5号", "", "诸葛亮"])
        self.assertEqual(adapter.enemy_heroes, ["诸葛亮", "司马懿"])
        adapter._player_hero = "蒲元"
        adapter._gold = 6000
        adapter._kda = (3, 1, 4)
        adapter._match_time_sec = 480.0
        adapter._in_match = True
        adv = adapter.item_advice()
        self.assertEqual(adv.extra.get("source"), "ai_kb")
        self.assertEqual(adv.target_item, "水晶靴")
        self.assertTrue(adv.is_full_item)
        summary = _live_state_summary(adapter, "玩家历史：0 场")
        self.assertIn("对面已识别英雄：诸葛亮、司马懿", summary)
        self.assertIn("出装建议", summary)
        self.assertIn("水晶靴", summary)
        self.assertIn("英雄资料（官方AI资料库）", summary)
        self.assertIn("加点顺序", summary)
        adapter.reset()
        self.assertEqual(adapter.enemy_heroes, [])

    def test_yaml_fallback_list_and_persona_rotation(self) -> None:
        from core.yaml_loader import _fallback_parse

        parsed = _fallback_parse(
            'id: demo\n'
            'qa_prefixes:\n'
            '  - "第一句"\n'
            '  - "第二句"\n'
            'templates:\n'
            '  player_kill:\n'
            '    - "漂亮！"\n'
            '    - "帅啊！"\n'
        )
        self.assertEqual(parsed["qa_prefixes"], ["第一句", "第二句"])
        self.assertEqual(parsed["templates"]["player_kill"], ["漂亮！", "帅啊！"])

        pm = PersonaManager(default_persona="bro")
        ev = GameEvent(game="m3guo", event="player_kill", priority=EventPriority.P3_EMOTION)
        outputs = [pm.render_template(ev).text for _ in range(3)]
        self.assertEqual(len(set(outputs)), 3)

        llm = FastLlmClient({"enabled": False}, pm)
        q1 = llm.answer_question("完全未知的问题A").text
        q2 = llm.answer_question("完全未知的问题B").text
        self.assertNotEqual(q1, q2)

    def test_ai_kb_clean_text_items_and_rag_sync(self) -> None:
        from adapters.m3guo import ai_kb

        cleaned = ai_kb.clean_text("聚气<CastTime>秒后\n\n\npUI/Item/I046.mst|e血玉翡翠")
        self.assertNotIn("<CastTime>", cleaned)
        self.assertNotIn("pUI/Item/", cleaned)
        self.assertIn("血玉翡翠", cleaned)

        brief = ai_kb.item_brief("跳石")
        self.assertIn("瞬移*疾电靴", brief)
        self.assertIn("金币", brief)

        news = ai_kb.load_news_entries("recommend-maps.json")
        self.assertGreaterEqual(len(news), 1)

        kb = StrategyKnowledgeBase()
        try:
            item_hits = kb.search_query("m3guo", "疾电靴多少钱什么效果", limit=2)
            self.assertGreaterEqual(len(item_hits), 1)
            self.assertIn("金币", item_hits[0])
            self.assertNotIn("pUI/", item_hits[0])

            # 默认 dt26 模式不得混入英霸官渡/军团出征；显式 mode="other" 时仍可检索
            dt26_hits = kb.search_query("m3guo", "英霸官渡有什么改动", limit=2, mode="dt26")
            self.assertFalse(any("英霸官渡" in h for h in dt26_hits))
            other_hits = kb.search_query("m3guo", "英霸官渡有什么改动", limit=2, mode="other")
            self.assertGreaterEqual(len(other_hits), 1)
            self.assertIn("英霸官渡", other_hits[0])
        finally:
            kb.close()

    def test_draft_pick_line_varies_phrasing(self) -> None:
        from adapters.m3guo import ai_kb

        avail = ["张飞", "小乔", "潘凤", "曹丕"]
        line1, _ = ai_kb.draft_pick_line(avail, picked_ally=["小乔"], picked_enemy=["董卓"])
        line2, _ = ai_kb.draft_pick_line(avail, picked_ally=["小乔"], picked_enemy=["董卓"])
        self.assertNotEqual(line1, line2)
        self.assertIn("董卓", line1)

    def test_dt26_official_guides_rag_retrieval(self) -> None:
        kb = StrategyKnowledgeBase()
        try:
            recipe_hits = kb.search_query("m3guo", "跳石合成配方是什么", limit=2)
            self.assertGreaterEqual(len(recipe_hits), 1)
            self.assertIn("速度之靴", recipe_hits[0])
            self.assertIn("闪耀之石", recipe_hits[0])

            counter_hits = kb.search_query("m3guo", "于禁怕谁克制，适合和谁搭档", limit=2)
            self.assertGreaterEqual(len(counter_hits), 1)
            self.assertIn("于禁", counter_hits[0])
            self.assertIn("净化驱魔剑", counter_hits[0])

            patch_hits = kb.search_query("m3guo", "12月娱乐三国无双改了什么侧边商店", limit=2)
            self.assertGreaterEqual(len(patch_hits), 1)
            self.assertIn("侧边商店", patch_hits[0])

            jungle_hits = kb.search_query("m3guo", "普通野怪和河道精元什么时候刷新", limit=2)
            self.assertGreaterEqual(len(jungle_hits), 1)
            self.assertIn("0:30", jungle_hits[0])

            boss_hits = kb.search_query("m3guo", "采矿钓鱼几分钟翻倍，炎魔攻击距离多少", limit=2)
            self.assertGreaterEqual(len(boss_hits), 1)
            self.assertIn("325", boss_hits[0])

            lane_hits = kb.search_query("m3guo", "打野和中路强势英雄推荐", limit=2)
            self.assertGreaterEqual(len(lane_hits), 1)
            self.assertIn("梦*甘宁", lane_hits[0])

            extra_item_hits = kb.search_query("m3guo", "御赐手套和金沙影多少钱", limit=3)
            self.assertGreaterEqual(len(extra_item_hits), 1)
            self.assertIn("2000", " ".join(extra_item_hits))
        finally:
            kb.close()

    def test_voice_commands_and_control_state(self) -> None:
        from core.voice_commands import CoachControlState, parse_voice_command

        c_mute = parse_voice_command("安静一分钟")
        self.assertIsNotNone(c_mute)
        self.assertEqual(c_mute.kind, "mute")
        self.assertEqual(c_mute.seconds, 60.0)

        c_verb = parse_voice_command("只报危险")
        self.assertEqual(c_verb.kind, "verbosity")
        self.assertEqual(c_verb.max_priority, EventPriority.P0_EMERGENCY)

        c_item = parse_voice_command("我买了跳石")
        self.assertEqual(c_item.kind, "item_owned")
        self.assertEqual(c_item.value, "跳石")

        c_replay = parse_voice_command("再说一遍")
        self.assertEqual(c_replay.kind, "replay")

        state = CoachControlState()
        state.set_last_spoken("撤退！")
        self.assertEqual(state.last_spoken, "撤退！")
        state.mute_for(60.0, now=100.0)
        self.assertFalse(state.should_speak(EventPriority.P0_EMERGENCY, now=120.0))
        self.assertTrue(state.should_speak(EventPriority.P0_EMERGENCY, now=170.0))
        state.set_max_priority(EventPriority.P0_EMERGENCY)
        self.assertFalse(state.should_speak(EventPriority.P2_ADVICE, now=170.0))
        self.assertTrue(state.should_speak(EventPriority.P0_EMERGENCY, now=170.0))

    def test_dynamic_timers_record_and_poll(self) -> None:
        from core.dynamic_timers import DynamicTimerManager

        tm = DynamicTimerManager()
        t = tm.try_record_from_text("记一下炎魔 2 分钟后刷", now=1000.0)
        self.assertIsNotNone(t)
        self.assertEqual(t.label, "炎魔")
        self.assertEqual(t.due_at, 1120.0)
        self.assertIn("炎魔", tm.summary(now=1000.0))
        self.assertEqual(tm.poll_due(now=1050.0), [])
        due = tm.poll_due(now=1100.0)
        self.assertEqual(len(due), 1)
        self.assertEqual(due[0].data["boss_name"], "炎魔")
        # 只提醒一次
        self.assertEqual(tm.poll_due(now=1105.0), [])

    def test_owned_item_awareness_skips_bought_item(self) -> None:
        from adapters.m3guo.item_advisor import ItemAdvisor

        advisor = ItemAdvisor()
        first = advisor.advise(gold=6500, hero="关羽", enemy_heroes=["诸葛亮", "司马懿"])
        second = advisor.advise(
            gold=6500,
            hero="关羽",
            enemy_heroes=["诸葛亮", "司马懿"],
            owned_items=[first.target_item],
        )
        self.assertNotEqual(first.target_item, second.target_item)

    def test_llm_multi_turn_history_passed_to_api(self) -> None:
        pm = PersonaManager(default_persona="bro")
        llm = FastLlmClient({"enabled": True, "api_key": "fake-key"}, pm)
        captured: list[list[dict]] = []

        def fake_chat(system_prompt, user_prompt, max_tokens, temperature, history=None):
            captured.append(list(history or []))
            return f"reply-{len(captured)}"

        llm._chat_completion = fake_chat  # type: ignore[method-assign]
        llm.answer_question("于禁怎么出装")
        llm.answer_question("那第二件呢")
        self.assertEqual(len(captured[0]), 0)
        self.assertEqual(len(captured[1]), 2)
        self.assertEqual(captured[1][0]["content"], "于禁怎么出装")
        self.assertEqual(captured[1][1]["content"], "reply-1")
        llm.clear_history()
        llm.answer_question("换个问题")
        self.assertEqual(len(captured[2]), 0)

    def test_enhanced_post_game_summary_and_cache_variants(self) -> None:
        from tools.build_emergency_cache import _build_p0_lines_from_personas

        store = MemoryStore()
        try:
            rec, out = build_post_game_summary(
                "coach",
                "于禁",
                8,
                3,
                6,
                gank_warnings=4,
                boss_alerts=2,
                result="win",
                deaths_after_warning=2,
                key_items=["瞬移*疾电靴", "御魔*青钢枪"],
                boss_timers_used=1,
            )
            store.save_match(rec)
            self.assertIn("2 次是在防抓预警后仍被击杀", out.text)
            self.assertIn("瞬移*疾电靴", out.text)
            self.assertIn("主动记时资源 1 次", out.text)
            ctx = store.build_player_context()
            self.assertIn("预警后阵亡共 2 次", ctx)
        finally:
            store.close()

        pm = PersonaManager(default_persona="bro")
        p0_lines = _build_p0_lines_from_personas(pm, "bro")
        self.assertGreaterEqual(len(p0_lines["low_hp_retreat"]), 3)
        for line in p0_lines["low_hp_retreat"]:
            self.assertNotIn("{", line)

    def test_perf_monitor_and_adaptive_capture_interval(self) -> None:
        from core.perf import PerfMonitor, adaptive_capture_interval, get_process_memory_mb
        from adapters.m3guo.screen_state import ScreenState

        self.assertAlmostEqual(
            adaptive_capture_interval(ScreenState.IN_GAME, True, fast_fps=2.5),
            0.4,
            places=2,
        )
        self.assertGreaterEqual(
            adaptive_capture_interval(ScreenState.HERO_SELECT, False, draft_fps=0.6),
            1.5,
        )
        self.assertGreaterEqual(
            adaptive_capture_interval(ScreenState.CITY, False, idle_fps=0.4),
            2.4,
        )
        self.assertGreaterEqual(
            adaptive_capture_interval(ScreenState.IN_GAME, True, window_minimized=True, minimized_interval_sec=1.2),
            1.2,
        )
        mon = PerfMonitor(window_size=5)
        mon.record_frame(grab_ms=4.0, process_ms=2.0, roi_only=True, skipped_static=True)
        mon.record_frame(grab_ms=6.0, process_ms=4.0, roi_only=False, skipped_static=False)
        mon.record_minimized_skip()
        snap = mon.snapshot()
        self.assertEqual(snap["frames_total"], 2)
        self.assertEqual(snap["frames_skipped_static"], 1)
        self.assertEqual(snap["frames_skipped_minimized"], 1)
        self.assertEqual(snap["roi_grabs"], 1)
        self.assertAlmostEqual(snap["avg_grab_ms"], 5.0, places=1)
        self.assertGreater(get_process_memory_mb(), 0.0)
        self.assertIn("内存约", mon.format_brief())

    def test_rules_highlight_events_and_owned_items_forwarding(self) -> None:
        from adapters.m3guo.rules import M3GuoRuleEngine

        engine = M3GuoRuleEngine()
        # 1) Prime baseline
        engine.evaluate(
            GameStateSnapshot(game="m3guo", timestamp=100, match_time_sec=100, phase=GamePhase.IN_GAME, player_hero="关羽", kills=0, deaths=0, gold=1000)
        )
        # 2) Multi-kill within 20s -> multi_kill_hype
        evs1 = engine.evaluate(
            GameStateSnapshot(game="m3guo", timestamp=110, match_time_sec=110, phase=GamePhase.IN_GAME, player_hero="关羽", kills=2, deaths=0, gold=1400)
        )
        names1 = {e.event for e in evs1}
        self.assertIn("multi_kill_hype", names1)
        self.assertTrue(any(e.data.get("highlight") for e in evs1 if e.event == "multi_kill_hype"))

        # 3) Low HP escape: <=22% then recover >=45% after >=5s
        engine.evaluate(
            GameStateSnapshot(game="m3guo", timestamp=120, match_time_sec=120, phase=GamePhase.IN_GAME, player_hero="关羽", hp_ratio=0.15, kills=2, deaths=0, gold=1400)
        )
        evs_esc = engine.evaluate(
            GameStateSnapshot(game="m3guo", timestamp=130, match_time_sec=130, phase=GamePhase.IN_GAME, player_hero="关羽", hp_ratio=0.60, kills=2, deaths=0, gold=1450)
        )
        self.assertIn("low_hp_escape", {e.event for e in evs_esc})

        # 4) Comeback moment on death streak >= 3
        evs_cb = engine.evaluate(
            GameStateSnapshot(game="m3guo", timestamp=160, match_time_sec=160, phase=GamePhase.IN_GAME, player_hero="关羽", kills=3, deaths=3, death_streak=3, gold=1900)
        )
        self.assertIn("comeback_moment", {e.event for e in evs_cb})

        # 5) Owned items forwarded through raw_meta are respected by rule engine
        e2 = M3GuoRuleEngine()
        e2.evaluate(
            GameStateSnapshot(game="m3guo", timestamp=10, match_time_sec=10, phase=GamePhase.IN_GAME, player_hero="于禁", gold=1000)
        )
        unbought = e2.evaluate(
            GameStateSnapshot(game="m3guo", timestamp=20, match_time_sec=20, phase=GamePhase.IN_GAME, player_hero="于禁", gold=2600, raw_meta={"owned_items": []})
        )
        bought = e2.evaluate(
            GameStateSnapshot(
                game="m3guo",
                timestamp=25,
                match_time_sec=25,
                phase=GamePhase.IN_GAME,
                player_hero="于禁",
                gold=2600,
                raw_meta={"owned_items": [e["buy_item"] for e in [x.data for x in unbought] if e.get("buy_item")]},
            )
        )
        if unbought and any(x.event in {"item_advice", "farm_item_ready"} for x in unbought):
            prev_item = next(x.data["buy_item"] for x in unbought if x.event in {"item_advice", "farm_item_ready"})
            for ev in bought:
                if ev.event in {"item_advice", "farm_item_ready"}:
                    self.assertNotEqual(ev.data.get("buy_item"), prev_item)

    def test_priority_queue_emergency_quiet_and_prune(self) -> None:
        q = EventPriorityQueue(max_size=8, emergency_quiet_sec=10.0)
        p0 = GameEvent(game="m3guo", event="gank_danger_near", priority=EventPriority.P0_EMERGENCY, timestamp=100.0)
        ok, interrupt = q.push(p0, now=100.0)
        self.assertTrue(ok)
        self.assertTrue(interrupt)
        # Low-priority chatter during P0 quiet window should be suppressed
        p3 = GameEvent(game="m3guo", event="player_kill", priority=EventPriority.P3_EMOTION, timestamp=104.0)
        ok_low, _ = q.push(p3, now=104.0)
        self.assertFalse(ok_low)
        # P1 objective should still pass during quiet window
        p1 = GameEvent(game="m3guo", event="boss_upcoming", priority=EventPriority.P1_OBJECTIVE, timestamp=105.0)
        ok_p1, _ = q.push(p1, now=105.0)
        self.assertTrue(ok_p1)
        # After quiet window expires, P3 is allowed again
        ok_after, _ = q.push(p3, now=115.0)
        self.assertTrue(ok_after)
        # Cooldown map pruning keeps memory bounded
        for i in range(80):
            q.push(
                GameEvent(game="m3guo", event=f"evt_{i}", priority=EventPriority.P2_ADVICE, cooldown_sec=1.0, timestamp=500.0 + i),
                now=500.0 + i,
            )
        self.assertLessEqual(len(q._last_emitted), 85)

    def test_persona_memory_affinity_and_highlights(self) -> None:
        store = MemoryStore()
        try:
            store.set_persona_note("companion", "称呼", "阿明")
            store.set_persona_note("coach", "偏好", "中路法核")
            self.assertEqual(store.get_persona_notes("companion")["称呼"], "阿明")
            self.assertNotIn("称呼", store.get_persona_notes("coach"))

            store.record_interaction("companion", kind="match", result="win")
            store.record_interaction("companion", kind="match", result="win")
            store.record_interaction("companion", kind="chat")
            store.record_highlight("companion", "关羽", "multi_kill_hype", "2 杀起飞！", "4/1/2")
            aff = store.get_persona_affinity("companion")
            self.assertEqual(aff["matches"], 2)
            self.assertEqual(aff["win_streak"], 2)
            self.assertEqual(aff["chats"], 1)
            self.assertEqual(aff["highlights"], 1)

            hls = store.recent_highlights(limit=3, persona_id="companion")
            self.assertEqual(len(hls), 1)
            self.assertEqual(hls[0].hero, "关羽")

            ctx = store.build_persona_context("companion")
            self.assertIn("一起打过 2 局", ctx)
            self.assertIn("连胜 2 局", ctx)
            self.assertIn("阿明", ctx)
        finally:
            store.close()

    def test_extended_voice_commands_and_bridge_events(self) -> None:
        from core.voice_commands import parse_voice_command

        self.assertEqual(parse_voice_command("性能状态").kind, "status")
        self.assertEqual(parse_voice_command("回顾高光").kind, "highlights")
        cmd_name = parse_voice_command("以后叫我阿明")
        self.assertEqual(cmd_name.kind, "set_preference")
        self.assertEqual(cmd_name.note_key, "称呼")
        self.assertEqual(cmd_name.value, "阿明")
        cmd_pref = parse_voice_command("记住我喜欢打中路")
        self.assertEqual(cmd_pref.kind, "set_preference")
        self.assertEqual(cmd_pref.value, "打中路")
        self.assertEqual(parse_voice_command("收起桌宠").value, "collapse")
        self.assertEqual(parse_voice_command("展开桌宠").value, "expand")

        bridge = VtuberBridgeClient(enabled=False, protocol_mode="generic")
        bridge.sync_status(screen_label="对局中", muted=False, verbosity="concise", timer_text="炎魔 30s", ram_mb=42.3)
        bridge.sync_highlight("multi_kill_hype", "漂亮双杀！")
        bridge.sync_mic_state("listening")
        bridge.sync_pet_visibility(True)
        types = [m.type for m in bridge.history]
        self.assertEqual(types, ["status_update", "highlight", "mic_state", "pet_visibility"])
        # History stays bounded
        for i in range(220):
            bridge.sync_mic_state("idle" if i % 2 == 0 else "thinking")
        self.assertLessEqual(len(bridge.history), 200)

    def test_ai_kb_release_cache_and_rag_meta_skip(self) -> None:
        from pathlib import Path
        import tempfile
        from adapters.m3guo import ai_kb

        if not ai_kb.has_data():
            self.skipTest("未抓取官方 AI 资料库")
        self.assertTrue(ai_kb.release_cache())
        # Should transparently reload on next access
        self.assertTrue(ai_kb.has_data())

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "kb.db"
            kb1 = StrategyKnowledgeBase(db_path)
            self.assertTrue(kb1.search_query("m3guo", "于禁怎么出装"))
            kb1.close()
            # Re-opening hits kb_meta cache and skips rewriting rows
            kb2 = StrategyKnowledgeBase(db_path)
            sig_row = kb2._conn.execute("SELECT value FROM kb_meta WHERE key = 'ai_kb_sig'").fetchone()
            self.assertIsNotNone(sig_row)
            self.assertTrue(kb2.search_query("m3guo", "炎魔怎么抢"))
            kb2.close()

    def test_select_build_and_hero_role_avoid_support_fallback(self) -> None:
        from adapters.m3guo import ai_kb
        from adapters.m3guo.item_advisor import hero_role

        if not ai_kb.has_data():
            self.skipTest("未抓取官方 AI 资料库")
        # 关羽在官方资料库中为法师/控制，不应被错配成物理或跌落到冷门辅助套
        self.assertEqual(hero_role("关羽"), "mage")
        b_gy = ai_kb.select_build("关羽", role=hero_role("关羽"))
        self.assertIsNotNone(b_gy)
        self.assertNotEqual(b_gy["lane"], "辅助")
        self.assertEqual(b_gy["damage"], "法术")
        # 即使调用方传入不匹配的 role，也不应跌落到低分冷门辅助套（左辞本身官方最高分为辅助套 16091）
        for name in ("关羽", "于禁", "文鸯", "猪悟能", "钟会"):
            b = ai_kb.select_build(name, role="assassin")
            self.assertIsNotNone(b, name)
            self.assertNotEqual(b["lane"], "辅助", f"{name} 不应跌落辅助套: {b}")
        b_zc = ai_kb.select_build("左辞", role="assassin")
        self.assertIsNotNone(b_zc)
        self.assertGreaterEqual(b_zc["score"], 16000.0)

    def test_llm_event_grounding_and_persona_switch_clears_history(self) -> None:
        pm = PersonaManager(default_persona="bro")
        llm = FastLlmClient({"enabled": True, "api_key": "test-key"}, pm)
        ev_item = GameEvent(
            game="m3guo",
            event="item_advice",
            priority=EventPriority.P2_ADVICE,
            data={"buy_item": "御魔*青钢枪", "target_item": "御魔*青钢枪", "advice_text": "金币3800够了，直接出御魔*青钢枪！"},
        )
        # 模型篡改装备名 → 回退本地模板
        llm._chat_completion = lambda *a, **k: "兄弟赶紧出闪耀之石冲啊！"  # type: ignore[method-assign]
        out_bad = llm.phrase_event(ev_item)
        self.assertFalse(out_bad.used_llm)
        self.assertIn("御魔*青钢枪", out_bad.text)

        # 模型冒充队友英雄说“等我控住” → 回退本地模板
        llm._chat_completion = lambda *a, **k: "御魔*青钢枪出了，等我控住他再上！"  # type: ignore[method-assign]
        out_role = llm.phrase_event(ev_item)
        self.assertFalse(out_role.used_llm)

        # 模型保留装备名且语气合规 → 正常采用
        llm._chat_completion = lambda *a, **k: "钱够啦，这波直接补青钢枪防对面控！"  # type: ignore[method-assign]
        out_ok = llm.phrase_event(ev_item)
        self.assertTrue(out_ok.used_llm)
        self.assertIn("青钢枪", out_ok.text)

        # 切换人设后多轮历史自动清空
        llm._chat_completion = lambda *a, **k: "收到！"  # type: ignore[method-assign]
        llm.answer_question("第一句")
        self.assertEqual(len(llm._history), 1)
        pm.switch("coach")
        seen_history: list = []

        def fake_chat(sys_p, user_p, max_tokens, temperature, history=None):
            seen_history.append(list(history or []))
            return "好的。"

        llm._chat_completion = fake_chat  # type: ignore[method-assign]
        llm.answer_question("第二句")
        self.assertEqual(seen_history[0], [])

    def test_dynamic_timer_dedupe_keys_do_not_collide(self) -> None:
        from core.dynamic_timers import DynamicTimerManager

        mgr = DynamicTimerManager()
        mgr.try_record_from_text("记一下炎魔 20 秒", now=100.0)
        mgr.try_record_from_text("记一下神符 20 秒", now=100.0)
        evs = mgr.poll_due(now=118.0)
        self.assertEqual(len(evs), 2)
        q = EventPriorityQueue()
        accepted = [q.push(ev, now=118.0)[0] for ev in evs]
        self.assertEqual(accepted, [True, True])

    def test_voice_commands_priority_and_false_positive_guards(self) -> None:
        from core.voice_commands import parse_voice_command

        cmd_concise = parse_voice_command("安静点")
        self.assertIsNotNone(cmd_concise)
        self.assertEqual(cmd_concise.kind, "verbosity")
        self.assertEqual(cmd_concise.value, "concise")

        self.assertIsNone(parse_voice_command("怎么安静打野"))
        self.assertIsNone(parse_voice_command("陪玩推荐换什么装备"))
        self.assertIsNone(parse_voice_command("我出了红甲还是跳石好"))
        self.assertEqual(parse_voice_command("我买了跳石").kind, "item_owned")
        self.assertEqual(parse_voice_command("换教练").value, "coach")

    def test_tts_generation_drops_stale_playback(self) -> None:
        from core.events import PersonaOutput

        tts = TtsClient(backend="console", play_audio=False)
        gen0 = tts.current_generation()
        gen1 = tts.cancel_current()
        self.assertGreater(gen1, gen0)
        out = PersonaOutput(text="过期消息", priority=EventPriority.P2_ADVICE)
        self.assertEqual(tts.speak(out, expected_gen=gen0), "stale")
        self.assertEqual(tts.speak(out, expected_gen=gen1), "console")

    def test_adapter_death_streak_and_replay_timestamp(self) -> None:
        from unittest import mock
        from adapters.m3guo.adapter import M3GuoAdapter

        adapter = M3GuoAdapter(roi_profile="firstperson_2560x1440", async_ocr=False)
        adapter._current_ts = 10.0
        adapter._mark_field_ok("clock")
        adapter._mark_field_ok("kda")
        self.assertEqual(adapter._field_ok_ts["clock"], 10.0)
        # 首次新证据只记 1 次命中，第二次新证据才确认进入对局
        self.assertFalse(adapter._update_match_state(now=11.0))
        adapter._mark_field_ok("clock", now=12.0)
        self.assertTrue(adapter._update_match_state(now=12.0))
        self.assertTrue(adapter.in_match)
        # 模拟连续阵亡：death_streak 应传到快照
        adapter._kda = (0, 1, 0)
        adapter._kda_primed_for_streak = True
        with mock.patch("adapters.m3guo.adapter.crop_region", return_value=object()):
            with mock.patch.object(adapter.ocr, "read_text", return_value="0/2/0"):
                adapter._slow_read_field("kda", object())
            with mock.patch.object(adapter.ocr, "read_text", return_value="0/3/0"):
                adapter._slow_read_field("kda", object())
            self.assertEqual(adapter._death_streak, 2)
            snap, _ = adapter._finalize_snapshot(12.5, None, [], [], [], None)
            self.assertEqual(snap.death_streak, 2)
            # 拿到击杀后连死清零
            with mock.patch.object(adapter.ocr, "read_text", return_value="1/3/0"):
                adapter._slow_read_field("kda", object())
            self.assertEqual(adapter._death_streak, 0)
        # 超过宽限窗口的回放时间戳应判定退出对局
        self.assertFalse(adapter._update_match_state(now=30.0))

    def test_yaml_inline_list_fallback_parse(self) -> None:
        from core.yaml_loader import _fallback_parse

        parsed = _fallback_parse("rules:\n  item_gold_thresholds: [1800, 2800, 4200]\n  mode: entertainment\n")
        self.assertEqual(parsed["rules"]["item_gold_thresholds"], [1800, 2800, 4200])
        self.assertEqual(parsed["rules"]["mode"], "entertainment")

    def test_classify_match_result_and_backfill(self) -> None:
        from adapters.m3guo.screen_state import classify_match_result

        self.assertEqual(classify_match_result("本场战绩 胜利 击/伤/助 详细数据"), "win")
        self.assertEqual(classify_match_result("本场战绩 失败 时间：18分19秒"), "loss")
        self.assertEqual(classify_match_result("平局 本局收益"), "draw")
        self.assertEqual(classify_match_result("胜利 失败"), "unknown")
        self.assertEqual(classify_match_result("城镇大厅 房间列表"), "unknown")

        store = MemoryStore()
        try:
            rec, _ = build_post_game_summary("bro", "赵云", 5, 2, 7, 2, 1, result="unknown")
            store.save_match(rec)
            store.record_interaction("bro", kind="match", result="unknown")
            self.assertTrue(store.update_latest_match_result("win", persona_id="bro"))
            self.assertEqual(store.recent_matches(1)[0].result, "win")
            self.assertEqual(store.get_persona_affinity("bro")["win_streak"], 1)
            # 已回填为 win 的记录不再被覆盖
            self.assertFalse(store.update_latest_match_result("loss", persona_id="bro"))
        finally:
            store.close()

    def test_adapter_fast_hp_fallback_and_result_consume(self) -> None:
        from unittest import mock
        from adapters.m3guo.adapter import M3GuoAdapter

        adapter = M3GuoAdapter(roi_profile="default")
        adapter.async_ocr = False
        adapter._mark_field_ok("clock", now=10.0)
        adapter._mark_field_ok("kda", now=10.0)
        adapter._update_match_state(now=10.0)
        adapter._mark_field_ok("clock", now=11.0)
        self.assertTrue(adapter._update_match_state(now=11.0))
        # default profile 的 hp_bar 没有 fill_x0/fill_x1，应兜底测量而非静默跳过
        self.assertNotIn("fill_x0", adapter.regions["hp_bar"])
        with mock.patch("adapters.m3guo.adapter.measure_bar_ratio", return_value=0.18) as mocked:
            snap, _ = adapter.process_fast_regions(minimap_crop=None, hp_bar_crop=object(), timestamp=11.5)
        self.assertTrue(mocked.called)
        self.assertAlmostEqual(snap.hp_ratio, 0.18, places=2)
        self.assertTrue(snap.is_alive)
        # 结算界面 OCR 应记录胜负并在 consume 后清空
        class _DummyFrame:
            flags = {"C_CONTIGUOUS": True}
            def __getitem__(self, item):
                return self
        with mock.patch.object(adapter.ocr, "read_text", return_value="本场战绩 胜利 详细数据 荣誉称号"):
            adapter._scan_screen(_DummyFrame())
        self.assertEqual(adapter.last_match_result, "win")
        self.assertEqual(adapter.consume_match_result(), "win")
        self.assertEqual(adapter.last_match_result, "unknown")

    def test_adapter_state_thread_safety(self) -> None:
        import threading
        from adapters.m3guo.adapter import M3GuoAdapter

        adapter = M3GuoAdapter(roi_profile="default")
        adapter.async_ocr = True
        errors: list[Exception] = []

        def _writer() -> None:
            try:
                for i in range(150):
                    adapter._mark_field_ok(f"f{i % 6}")
            except Exception as exc:
                errors.append(exc)

        def _reader() -> None:
            try:
                for _ in range(150):
                    adapter._update_match_state()
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_writer)
        t2 = threading.Thread(target=_reader)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertEqual(errors, [])

    def test_alert_chime_hybrid_p0_and_entity_check(self) -> None:
        from pathlib import Path
        import tempfile
        import wave
        from core.events import PersonaOutput
        from main import _p0_has_specific_entity
        from voice.tts_client import ALERT_CHIME_FILENAME, TtsClient, ensure_alert_chime

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            chime = ensure_alert_chime(cache_dir / ALERT_CHIME_FILENAME)
            self.assertTrue(chime.exists())
            with wave.open(str(chime), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertGreater(wf.getnframes() / wf.getframerate(), 0.1)

            fake_wav = cache_dir / "bro_gank_danger_near.wav"
            fake_wav.write_bytes(chime.read_bytes())
            tts = TtsClient(backend="console", cache_dir=cache_dir, play_audio=False, p0_mode="hybrid")
            out = PersonaOutput(
                text="兄弟快退！对面赵统贴脸了！",
                emotion="urgent",
                intensity=0.95,
                priority=EventPriority.P0_EMERGENCY,
                source_event="gank_danger_near",
                cache_key="bro_gank_danger_near",
            )
            self.assertEqual(tts.speak(out, skip_cache=True), "console")
            self.assertEqual(tts.cache_hits, 0)
            self.assertEqual(tts.speak(out, skip_cache=False), "cache")
            self.assertEqual(tts.cache_hits, 1)

        ev_named = GameEvent(game="m3guo", event="gank_danger_near", priority=EventPriority.P0_EMERGENCY, data={"enemies": ["对面赵统"]})
        ev_generic = GameEvent(game="m3guo", event="gank_warning", priority=EventPriority.P0_EMERGENCY, data={"missing": "对面1号"})
        self.assertTrue(_p0_has_specific_entity(ev_named))
        self.assertFalse(_p0_has_specific_entity(ev_generic))

    def test_post_game_trends_card_llm_recap_and_command(self) -> None:
        from pathlib import Path
        import tempfile
        from brain.match_summary import render_match_card_html, save_match_card
        from core.events import PersonaOutput
        from core.voice_commands import parse_voice_command

        cmd = parse_voice_command("查看复盘")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.kind, "recap")

        prev = [
            build_post_game_summary("coach", "关羽", 4, 6, 3, 2, 1, result="loss", deaths_after_warning=2)[0],
            build_post_game_summary("coach", "关羽", 6, 5, 4, 3, 1, result="win")[0],
        ]
        rec, out = build_post_game_summary(
            "coach",
            "关羽",
            9,
            2,
            7,
            gank_warnings=3,
            boss_alerts=2,
            result="win",
            deaths_after_warning=0,
            recent_matches=prev,
        )
        self.assertIn("胜利！", out.text)
        self.assertIn("生存意识明显进步", out.text)
        html_doc = render_match_card_html(rec, persona_name="冷静教练", trend_note="近 2 局 1 胜 1 负")
        self.assertIn("9 / 2 / 7", html_doc)
        self.assertIn("关羽", html_doc)
        self.assertIn("胜利", html_doc)

        with tempfile.TemporaryDirectory() as tmp:
            card_path = save_match_card(rec, Path(tmp) / "recap.html", persona_name="冷静教练")
            self.assertTrue(card_path.exists())

        pm = PersonaManager(default_persona="bro")
        llm = FastLlmClient({"enabled": True, "api_key": "fake-key"}, pm)
        llm._chat_completion = lambda *a, **kw: "这把关羽 9/2/7 漂亮，防抓执行越来越稳！"  # type: ignore[method-assign]
        polished = llm.summarize_match(
            hero="关羽", kills=9, deaths=2, assists=7, result="win",
            gank_warnings=3, deaths_after_warning=0, boss_alerts=2, base_output=out,
        )
        self.assertTrue(polished.used_llm)
        self.assertIn("9/2/7", polished.text)

        # 若 LLM 编造了错误 KDA，必须回退到本地模板
        llm._chat_completion = lambda *a, **kw: "这把关羽 99/0/0 乱杀！"  # type: ignore[method-assign]
        fallback_out = PersonaOutput(text=out.text, emotion="calm", intensity=0.6, priority=EventPriority.P3_EMOTION, source_event="post_game_summary")
        checked = llm.summarize_match(
            hero="关羽", kills=9, deaths=2, assists=7, result="win",
            gank_warnings=3, deaths_after_warning=0, boss_alerts=2, base_output=fallback_out,
        )
        self.assertFalse(checked.used_llm)
        self.assertEqual(checked.text, out.text)

    def test_auto_calibrate_adds_hp_fill_bounds_and_setup_check(self) -> None:
        from pathlib import Path
        import tempfile
        from core.config import AppConfig
        from core.setup_check import format_readiness_report, run_readiness_check
        from tools.auto_calibrate import parse_vlm_calibration_json

        raw = '{"ui_mode":"革新模式","regions":{"hp_bar":{"x":0.3,"y":0.9,"w":0.2,"h":0.03}}}'
        ui_mode, regions = parse_vlm_calibration_json(raw)
        self.assertEqual(ui_mode, "革新模式")
        self.assertIn("fill_x0", regions["hp_bar"])
        self.assertIn("fill_x1", regions["hp_bar"])
        self.assertLess(regions["hp_bar"]["fill_x0"], regions["hp_bar"]["fill_x1"])

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "config.yaml").write_text('llm:\n  api_key: "secret-should-not-leak"\nvision:\n  roi_profile: "default"\n', encoding="utf-8")
            roi_dir = base / "adapters" / "m3guo"
            roi_dir.mkdir(parents=True)
            (roi_dir / "roi_profiles.json").write_text('{"default":{},"firstperson_2560x1440":{}}', encoding="utf-8")
            cfg = AppConfig(vision={"roi_profile": "default"}, llm={"api_key": "secret-should-not-leak"})
            items = run_readiness_check(root=base, cfg=cfg)
            report = format_readiness_report(items)
            self.assertNotIn("secret-should-not-leak", report)
            self.assertIn("firstperson_2560x1440", report)
            self.assertIn("缺少配置段", report)

    def test_decision_logger_sanitizes_and_rotates(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        from core.decision_log import DecisionLogger

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            # 预置旧文件验证滚动保留
            for d in ("20260101", "20260102", "20260103"):
                (log_dir / f"decisions_{d}.jsonl").write_text("{}\n", encoding="utf-8")
            logger = DecisionLogger(log_dir, max_files=2)
            logger.log(
                "gank_warning",
                priority=0,
                accepted=True,
                reason="accepted",
                latency_ms=4.2,
                meta={"api_key": "sk-secret", "enemy": "赵统"},
            )
            files = sorted(log_dir.glob("decisions_*.jsonl"))
            self.assertEqual(len(files), 2)
            latest = files[-1].read_text(encoding="utf-8").strip()
            obj = json.loads(latest)
            self.assertEqual(obj["meta"]["api_key"], "***")
            self.assertEqual(obj["meta"]["enemy"], "赵统")

    def test_soft_quiet_mode_keeps_p0_only(self) -> None:
        from core.voice_commands import CoachControlState, parse_voice_command

        cmd = parse_voice_command("安静一下")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.kind, "quiet")

        state = CoachControlState()
        state.quiet_for(60.0, now=100.0)
        self.assertTrue(state.is_quiet(now=120.0))
        self.assertTrue(state.should_speak(EventPriority.P0_EMERGENCY, now=120.0))
        self.assertFalse(state.should_speak(EventPriority.P1_OBJECTIVE, now=120.0))
        self.assertFalse(state.should_speak(EventPriority.P3_EMOTION, now=120.0))
        state.unmute()
        self.assertFalse(state.is_quiet(now=120.0))
        self.assertTrue(state.should_speak(EventPriority.P2_ADVICE, now=120.0))

    def test_rules_context_denoising_advantage_and_base_safe(self) -> None:
        engine = M3GuoRuleEngine({"gank_missing_sec": 8.0, "gank_missing_early_sec": 12.0})
        # 1) 己方基地安全区内抑制消失抓人误报
        s_safe = GameStateSnapshot(
            game="m3guo", timestamp=400, match_time_sec=400, phase=GamePhase.IN_GAME,
            is_overextended=True, missing_enemies={"司马懿": 15.0},
            raw_meta={"near_ally_base": True},
        )
        ev_safe = engine.evaluate(s_safe)
        self.assertFalse(any(e.event == "gank_warning" for e in ev_safe))
        # 2) 前期 (<6m) 使用 gank_missing_early_sec
        s_early = GameStateSnapshot(
            game="m3guo", timestamp=401, match_time_sec=200, phase=GamePhase.IN_GAME,
            is_overextended=True, missing_enemies={"司马懿": 10.0},
        )
        ev_early = engine.evaluate(s_early)
        self.assertFalse(any(e.event == "gank_warning" for e in ev_early))
        # 3) 大优势残局（enemies_alive<=2）hp=0.18 不应误喊残血撤退
        s_adv = GameStateSnapshot(
            game="m3guo", timestamp=500, match_time_sec=500, phase=GamePhase.IN_GAME,
            hp_ratio=0.18, enemies_alive=2,
        )
        ev_adv = engine.evaluate(s_adv)
        self.assertFalse(any(e.event == "low_hp_retreat" for e in ev_adv))
        # 低于 chase 阈值 (0.12) 仍会告警
        s_crit = GameStateSnapshot(
            game="m3guo", timestamp=501, match_time_sec=501, phase=GamePhase.IN_GAME,
            hp_ratio=0.09, enemies_alive=2,
        )
        ev_crit = engine.evaluate(s_crit)
        self.assertTrue(any(e.event == "low_hp_retreat" for e in ev_crit))

    def test_item_bar_adapter_reload_and_draft_aspect(self) -> None:
        from adapters.m3guo.adapter import M3GuoAdapter
        from adapters.m3guo.hero_select import compute_layout_transform
        from adapters.m3guo.item_bar import ItemBarTracker, parse_item_ocr_names, slot_regions_from_bar

        slots = slot_regions_from_bar({"x": 0.6, "y": 0.88, "w": 0.12, "h": 0.10})
        self.assertEqual(len(slots), 6)
        found = parse_item_ocr_names("已获得 抵挡*红龙鳞甲 与 青钢枪", known_items={"抵挡*红龙鳞甲", "御魔*青钢枪"})
        self.assertIn("抵挡*红龙鳞甲", found)
        self.assertIn("御魔*青钢枪", found)
        tracker = ItemBarTracker()
        self.assertEqual(tracker.detect(None, {}), [])

        adapter = M3GuoAdapter(roi_profile="default")
        self.assertEqual(adapter.sync_owned_items(["跳石", "瞬移*疾电靴"]), 1)
        adapter.reload_roi_profile({"clock": {"x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}})
        self.assertIn("clock", adapter.regions)
        self.assertNotIn("minimap", adapter.regions)

        # 非 16:9 等比居中映射
        sx, sy, ox, oy = compute_layout_transform(3440, 1440)
        self.assertAlmostEqual(sx, sy, places=3)
        self.assertGreater(ox, 0.0)
        self.assertEqual(oy, 0.0)
        sx2, sy2, ox2, oy2 = compute_layout_transform(1920, 1200)
        self.assertAlmostEqual(sx2, sy2, places=3)
        self.assertEqual(ox2, 0.0)
        self.assertGreater(oy2, 0.0)

    def test_lifecycle_lines_and_dashboard_html(self) -> None:
        from pathlib import Path
        import tempfile
        from brain.match_summary import build_lifecycle_line, render_dashboard_html, save_dashboard

        m1 = build_post_game_summary("bro", "关羽", 8, 2, 5, 3, 1, result="win", deaths_after_warning=0)[0]
        m2 = build_post_game_summary("bro", "赵云", 4, 5, 6, 2, 1, result="loss", deaths_after_warning=1)[0]
        open_line = build_lifecycle_line("match_start", persona_id="bro", recent_matches=[m1, m2], win_streak=3)
        self.assertIsNotNone(open_line)
        self.assertIn("3 连胜", open_line.text)
        bye_line = build_lifecycle_line("lobby_return", persona_id="coach")
        self.assertIsNotNone(bye_line)

        html_doc = render_dashboard_html(
            [m1, m2],
            persona_name="开黑老哥",
            affinity={"matches": 2, "chats": 5, "highlights": 1},
        )
        self.assertIn("50%", html_doc)
        self.assertIn("<svg", html_doc)
        self.assertIn("80%", html_doc)  # 防抓躲避率 1 - 1/5 = 80%
        with tempfile.TemporaryDirectory() as tmp:
            p = save_dashboard([m1, m2], Path(tmp) / "dashboard.html")
            self.assertTrue(p.exists())

    def test_replay_evaluator_metrics(self) -> None:
        from tools.replay_tester import evaluate_predictions

        events = [
            {"ts": 205.0, "event": "gank_warning"},
            {"ts": 400.0, "event": "gank_danger_near"},  # 误报
        ]
        truth = {
            "gank_windows": [{"start": 210.0, "end": 235.0}],
            "final_kda": [5, 3, 7],
            "result": "win",
        }
        rep = evaluate_predictions(
            events, truth,
            frame_latencies_ms=[10.0, 20.0, 30.0, 100.0],
            observed_kda=(5, 3, 7),
            observed_result="win",
        )
        self.assertAlmostEqual(rep["gank_precision"], 0.5, places=3)
        self.assertAlmostEqual(rep["gank_recall"], 1.0, places=3)
        self.assertEqual(rep["gank_avg_lead_sec"], 30.0)
        self.assertTrue(rep["kda_exact_match"])
        self.assertTrue(rep["result_exact_match"])
        self.assertGreaterEqual(rep["latency_p95_ms"], rep["latency_p50_ms"])

    def test_config_migration_settings_ui_and_bundle_spec(self) -> None:
        from pathlib import Path
        import tempfile
        from core.config import load_config, save_config_updates
        from core.settings_ui import build_updates_from_payload, render_settings_page
        from tools.build_windows_bundle import write_spec

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.yaml"
            cfg_path.write_text('persona: "coach"\nllm:\n  api_key: "sk-hidden-value"\n', encoding="utf-8")
            updates = build_updates_from_payload({
                "persona": "companion",
                "roi_profile": "firstperson_2560x1440",
                "p0_mode": "hybrid",
                "trigger_mode": "ptt",
                "ptt_key": "f8",
                "auto_calibrate": True,
                "local_pet": True,
                "api_key": "",
            })
            save_config_updates(cfg_path, updates)
            loaded = load_config(cfg_path)
            self.assertEqual(loaded.persona, "companion")
            self.assertEqual(loaded.vision["roi_profile"], "firstperson_2560x1440")
            self.assertTrue(loaded.vision["auto_calibrate"])
            self.assertEqual(loaded.tts["p0_mode"], "hybrid")
            self.assertEqual(loaded.llm["api_key"], "sk-hidden-value")  # 留空保留原有 Key
            page = render_settings_page(cfg_path)
            self.assertNotIn("sk-hidden-value", page)
            self.assertIn("Game Coach AI · 本地设置向导", page)

            spec = write_spec(Path(tmp) / "game_coach.spec")
            self.assertIn("uac_admin=True", spec.read_text(encoding="utf-8"))

    def test_main_live_imports_event_priority(self) -> None:
        import ast
        from pathlib import Path

        src = Path("main.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imports = {
            a.asname or a.name
            for n in ast.walk(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom))
            for a in n.names
        }
        self.assertIn("EventPriority", imports)
        self.assertIn("enable_dpi_awareness", imports)

    def test_adapter_needs_slow_ocr_soon_respects_item_bar_key(self) -> None:
        import time
        from adapters.m3guo.adapter import M3GuoAdapter

        ad = M3GuoAdapter()
        ad._in_match = True
        ad.regions = {
            "minimap": {"x": 0.0, "y": 0.7, "w": 0.2, "h": 0.3},
            "hp_bar": {"x": 0.3, "y": 0.9, "w": 0.2, "h": 0.03},
            "item_bar": {"x": 0.5, "y": 0.9, "w": 0.15, "h": 0.08},
        }
        ad._next_due = {"_item_bar": time.monotonic() + 10.0}
        self.assertFalse(ad.needs_slow_ocr_soon())
        ad._next_due = {"_item_bar": time.monotonic() - 1.0}
        self.assertTrue(ad.needs_slow_ocr_soon())

    def test_rag_slang_expansion_recall(self) -> None:
        from brain.rag_sqlite import StrategyKnowledgeBase, expand_slang_terms

        terms = expand_slang_terms("对面控多咋办")
        self.assertIn("御魔", terms)
        kb = StrategyKnowledgeBase(":memory:")
        try:
            hits = kb.search_query("m3guo", "对面控多咋办")
            self.assertTrue(any("御魔" in h or "红甲" in h for h in hits))
            armor_hits = kb.search_query("m3guo", "这把刮痧打不动肉")
            self.assertTrue(any("碎甲之锥" in h or "刃盾" in h or "出装" in h for h in armor_hits))
        finally:
            kb.close()

    def test_tts_wait_until_idle_and_non_interrupt_param(self) -> None:
        import time
        from voice.tts_client import TtsClient

        tts = TtsClient(backend="console", play_audio=False)
        self.assertTrue(tts.wait_until_idle(timeout_sec=0.1))
        tts.play_audio = True
        tts._speaking_until = time.monotonic() + 0.06
        self.assertTrue(tts.wait_until_idle(timeout_sec=0.5))
        self.assertFalse(tts.is_speaking())

    def test_perf_dpi_and_diagnostics_dashboard(self) -> None:
        from brain.match_summary import compute_player_diagnostics, render_dashboard_html
        from brain.memory_store import MatchRecord
        from core.perf import enable_dpi_awareness, trim_process_memory

        self.assertIsInstance(enable_dpi_awareness(), bool)
        self.assertIsInstance(trim_process_memory(empty_working_set=False), int)

        matches = [
            MatchRecord(hero="关羽", kills=5, deaths=6, assists=4, result="loss", gank_warnings=4, summary="", deaths_after_warning=2, boss_timers_used=0),
            MatchRecord(hero="关羽", kills=8, deaths=3, assists=7, result="win", gank_warnings=2, summary="", deaths_after_warning=1, boss_timers_used=0),
        ]
        diag = compute_player_diagnostics(matches)
        self.assertEqual(diag["games"], 2)
        self.assertAlmostEqual(float(diag["warn_death_rate"]), 0.5, places=2)
        self.assertIn("50%", str(diag["diagnosis"]))
        html_out = render_dashboard_html(matches)
        self.assertIn("私教诊断：", html_out)
        self.assertIn("50%", html_out)

    def test_star_hero_ocr_resolution(self) -> None:
        from adapters.m3guo import ai_kb

        kb = ai_kb.load_ai_kb()
        star_heroes = [n for n in (kb.get("heroes") or {}) if "*" in n]
        self.assertGreaterEqual(len(star_heroes), 20)
        for name in star_heroes:
            no_star = name.replace("*", "")
            self.assertEqual(ai_kb.resolve_hero_name(no_star), name)
            self.assertIsNotNone(ai_kb.get_hero(no_star))
        self.assertEqual(ai_kb.resolve_hero_name("梦＊关羽"), "梦*关羽")
        self.assertEqual(ai_kb.resolve_hero_name("墨子"), "墨家传人")
        self.assertEqual(ai_kb.resolve_hero_name("左慈"), "左辞")

    def test_item_advisor_respects_counter_order_and_recipes(self) -> None:
        from adapters.m3guo import ai_kb
        from adapters.m3guo.item_advisor import ROUTES, ItemAdvisor

        # 单一价格源校验：ROUTES 所有核心装备及台阶必须与 ai_kb.items 一致
        items = ai_kb.load_ai_kb().get("items") or {}
        for rname, route in ROUTES.items():
            self.assertIn(rname, items, f"ROUTES 缺少装备: {rname}")
            self.assertEqual(int(items[rname]["price"]), route.cost, f"{rname} 价格漂移")
            for sname, scost in route.steps:
                self.assertIn(sname, items, f"台阶缺少装备: {sname}")
                self.assertEqual(int(items[sname]["price"]), scost, f"{sname} 价格漂移")

        # 红甲别名一致性
        self.assertEqual(ai_kb.get_item("红甲")[0], "抵挡*红龙鳞甲")
        self.assertEqual(ai_kb.get_item("不屈巨枪")[0], "赤红*不屈巨枪")

        az = ItemAdvisor()
        # 关羽 2200 金目标瞬移*疾电靴(3200) -> 走真实配方推荐闪耀之石(2150)而非速度之靴(500)
        gy = az.advise(gold=2200, hero="关羽", enemy_heroes=["司马懿", "诸葛亮"], kills=2, match_time_sec=240)
        self.assertEqual(gy.target_item, "瞬移*疾电靴")
        self.assertEqual(gy.buy_item, "闪耀之石")

        # 华佗(辅助) 对阵 3 物理 3800 金 -> 绝不能在“先补护甲”提示下推落雷神杖
        ht = az.advise(
            gold=3800,
            hero="华佗",
            enemy_heroes=["于禁", "马超", "黄忠"],
            deaths=2,
            assists=5,
            match_time_sec=480,
            owned_items=["瞬移*疾电靴"],
        )
        self.assertNotEqual(ht.buy_item, "落雷神杖")
        self.assertNotEqual(ht.target_item, "落雷神杖")

        # select_build 必须拆分出 <=6 格且无 .3 后缀的主路线
        b = ai_kb.select_build("于禁", role="tank")
        self.assertIsNotNone(b)
        self.assertLessEqual(len(b["core_items"]), 6)
        self.assertFalse(any(".3" in x for x in b["core_items"]))

    def test_item_recipes_match_official_kb(self) -> None:
        """配方数据必须与官方资料库一致：配件/卷轴存在且价格合计等于成品价格。"""
        from adapters.m3guo import ai_kb

        kb = ai_kb.load_ai_kb()
        items = kb.get("items") or {}
        recipes = ai_kb.load_item_recipes()
        self.assertGreaterEqual(len(recipes), 11)
        for target, recipe in recipes.items():
            self.assertIn(target, items, f"配方成品不在 DT26 装备中: {target}")
            parts = list(recipe.get("components") or []) + [str(recipe.get("scroll") or "")]
            self.assertTrue(all(parts), f"{target} 配方缺配件或卷轴")
            total = 0
            for name in parts:
                self.assertIn(name, items, f"{target} 的配件/卷轴不在装备库: {name}")
                total += int(items[name]["price"])
            self.assertEqual(
                total,
                int(items[target]["price"]),
                f"{target} 配方配件总价 {total} != 成品价格 {items[target]['price']}",
            )
        # 关键回归：红龙鳞甲由诸侯王冠+回复*太守之印合成（不能误配抗魔皮甲）
        self.assertEqual(ai_kb.item_components("抵挡*红龙鳞甲"), [("诸侯王冠", 2000), ("回复*太守之印", 1750)])
        self.assertEqual(ai_kb.item_components("治疗*麒麟血魄"), [("血魔*麒麟心", 3300), ("岩石结晶", 500)])
        jsz = dict(ai_kb.item_components("金沙影"))
        self.assertIn("剑魂", jsz)

    def test_tts_sanitizer_and_qa_emotion(self) -> None:
        from voice.text_sanitizer import sanitize_for_tts

        self.assertEqual(sanitize_for_tts("推荐出禁魔*噬魂古杖.3！"), "推荐出禁魔噬魂古杖三级！")
        self.assertEqual(sanitize_for_tts("瞬移*疾电靴 3.5 秒"), "瞬移疾电靴 3.5 秒")
        self.assertEqual(sanitize_for_tts("梦*关羽"), "梦关羽")

        pm = PersonaManager(default_persona="companion")
        llm = FastLlmClient({"enabled": False}, pm)
        emo, _ = llm.infer_qa_emotion("我连败了心态崩了")
        self.assertEqual(emo, "comfort")
        emo2, _ = llm.infer_qa_emotion("刚刚五杀爽爆了")
        self.assertEqual(emo2, "hyped")
        out = llm.answer_question("我连败了心态崩了")
        self.assertEqual(out.emotion, "comfort")

    def test_event_kb_query_and_dt26_rag_guides(self) -> None:
        from core.command_router import event_kb_query

        self.assertIn("推塔", event_kb_query("push_tower_window"))
        self.assertIn("于禁", event_kb_query("lane_opening_tip", "于禁"))
        kb = StrategyKnowledgeBase()
        try:
            rev = kb.search_query("m3guo", "逆风怎么翻盘", limit=2)
            self.assertGreaterEqual(len(rev), 1)
            self.assertIn("逆风", rev[0])
            newbie = kb.search_query("m3guo", "我是新手玩什么英雄", limit=2)
            self.assertGreaterEqual(len(newbie), 1)
            self.assertFalse(any("军团出征" in h for h in newbie))
            bear = kb.search_query("m3guo", "现在是几分钟刷熊王", limit=2)
            self.assertTrue(any("5 分钟" in h or "12:30" in h for h in bear))
            start = kb.search_query("m3guo", "开局买什么装备", limit=2)
            self.assertTrue(any("出门装" in h or "生命瓶" in h for h in start))
        finally:
            kb.close()

    def test_timeline_buffer_and_death_autopsy(self) -> None:
        from core.timeline_buffer import TimelineBuffer

        tb = TimelineBuffer(max_sec=60.0)
        tb.record_snapshot(ts=10.0, match_time_sec=300, hp_ratio=0.9, gold=3450, kda=(1, 0, 0), enemies_near=["董卓"], allies_near=0, camera_away=True)
        tb.record_event("gank_danger_near", detail="董卓", ts=11.0, match_time_sec=301, hp_ratio=0.6, gold=3450, kda=(1, 0, 0), enemies_near=["董卓"], allies_near=0, camera_away=True)
        tb.record_event("player_death", detail="", ts=15.0, match_time_sec=305, hp_ratio=0.0, gold=3450, kda=(1, 1, 0), enemies_near=["董卓"], allies_near=0, camera_away=True)
        autopsy = tb.last_death
        self.assertIsNotNone(autopsy)
        self.assertTrue(autopsy.camera_away)
        self.assertTrue(autopsy.had_warning)
        self.assertIn("切屏", autopsy.summary)
        self.assertIn("董卓", autopsy.summary)
        self.assertIn("3450", autopsy.summary)

    def test_camera_away_and_ally_count_resolution(self) -> None:
        from adapters.m3guo.minimap_enemy import resolve_player_and_camera

        pos, away, allies = resolve_player_and_camera(
            camera_pos=(0.8, 0.2),
            ally_positions=[(0.2, 0.8), (0.25, 0.78)],
            prev_player_pos=(0.19, 0.81),
        )
        self.assertEqual(pos, (0.2, 0.8))
        self.assertTrue(away)
        self.assertEqual(allies, 1)

    def test_rules_new_events_and_combat_silence(self) -> None:
        engine = M3GuoRuleEngine({"mode": "entertainment"})
        # 初始帧建基线（精元提醒窗口前）
        engine.evaluate(GameStateSnapshot(game="m3guo", timestamp=1.0, match_time_sec=80, phase=GamePhase.IN_GAME, player_hero="关羽", hp_ratio=1.0, gold=1000))
        # 精元提醒
        ev_rune = engine.evaluate(GameStateSnapshot(game="m3guo", timestamp=2.0, match_time_sec=105, phase=GamePhase.IN_GAME, player_hero="关羽", hp_ratio=1.0, gold=1000))
        self.assertTrue(any(e.event == "rune_upcoming" for e in ev_rune))
        # 助攻连跳夸赞
        ev_ast = engine.evaluate(GameStateSnapshot(game="m3guo", timestamp=10.0, match_time_sec=250, phase=GamePhase.IN_GAME, player_hero="关羽", hp_ratio=0.95, gold=1500, assists=2, enemy_heroes=["甘宁"]))
        self.assertTrue(any(e.event == "assist_cheer" for e in ev_ast))
        self.assertTrue(any(e.event == "enemy_invisible_ward_tip" for e in ev_ast))
        # 激战态检测
        engine.evaluate(GameStateSnapshot(game="m3guo", timestamp=11.0, match_time_sec=251, phase=GamePhase.IN_GAME, player_hero="关羽", hp_ratio=0.60, gold=1500))
        self.assertTrue(engine.in_combat)
        # 15m 采矿翻倍
        ev_ms = engine.evaluate(GameStateSnapshot(game="m3guo", timestamp=20.0, match_time_sec=905, phase=GamePhase.IN_GAME, player_hero="关羽", hp_ratio=0.95, gold=3000))
        self.assertTrue(any(e.event == "economy_milestone" for e in ev_ms))

    def test_intent_router_and_bm25(self) -> None:
        from brain.bm25 import Bm25Index
        from brain.intent_router import (
            INTENT_DEATH_AUTOPSY,
            INTENT_EMOTIONAL,
            INTENT_ITEM_BUILD,
            INTENT_MAP_TIMING,
            classify_user_intent,
        )

        self.assertEqual(classify_user_intent("我刚才为什么死了").intent, INTENT_DEATH_AUTOPSY)
        self.assertEqual(classify_user_intent("连败心态崩了").intent, INTENT_EMOTIONAL)
        self.assertEqual(classify_user_intent("现在几分钟刷熊王").intent, INTENT_MAP_TIMING)
        self.assertEqual(classify_user_intent("出跳石还是红甲").intent, INTENT_ITEM_BUILD)

        idx = Bm25Index()
        idx.build([
            ("逆风", "翻盘 守塔", "逆风局先停止单带，守高地补保命装"),
            ("对线", "补刀 抢2", "开局抢2级打技能差"),
        ])
        res = idx.search("逆风怎么翻盘", limit=1)
        self.assertEqual(len(res), 1)
        self.assertIn("守高地", res[0][2])

    def test_profile_extractor_story_events_micro_hud_and_ban(self) -> None:
        from adapters.m3guo import ai_kb
        from brain.match_summary import build_lifecycle_line
        from brain.memory_store import MemoryStore
        from brain.profile_extractor import extract_player_notes
        from ui_bridge.micro_hud import MicroHudModel

        notes = extract_player_notes("以后叫我阿杰，我主玩马超，最近连败心态崩了")
        self.assertEqual(notes.get("称呼"), "阿杰")
        self.assertEqual(notes.get("主玩英雄"), "马超")
        self.assertIn("近期心态", notes)

        line = build_lifecycle_line("match_start", persona_id="bro", persona_notes={"称呼": "阿杰", "next_goal": "少单带"})
        self.assertIsNotNone(line)
        self.assertIn("阿杰", line.text)
        self.assertIn("少单带", line.text)

        mem = MemoryStore(":memory:")
        try:
            mem.record_story_event("bro", "关羽", "comeback", "连死后反杀翻盘", "hyped")
            stories = mem.recent_story_events(limit=3, persona_id="bro")
            self.assertEqual(len(stories), 1)
            self.assertIn("反杀", str(stories[0]["summary"]))
        finally:
            mem.close()

        hud = MicroHudModel()
        hud.handle("window_mode", {"mode": "in_game_minimal"})
        self.assertTrue(hud.state.visible)
        hud.handle("speak", {"source_event": "item_advice", "text": "先出闪耀之石"})
        self.assertIn("闪耀之石", hud.state.compact_line())

        bans = ai_kb.recommend_ban_picks(preferred_heroes=["于禁"], top_n=3)
        self.assertGreaterEqual(len(bans), 1)
        self.assertNotIn("于禁", bans)

    def test_wav_concat_hotkeys_and_updater_validation(self) -> None:
        import tempfile
        from pathlib import Path
        from core.hotkeys import GlobalHotkeyManager
        from core.updater import apply_manifest_updates
        from voice.tts_client import concat_wav_segments, ensure_alert_chime

        with tempfile.TemporaryDirectory() as td:
            p1 = ensure_alert_chime(Path(td) / "a.wav")
            p2 = ensure_alert_chime(Path(td) / "b.wav")
            raw = concat_wav_segments([p1, p2], out_path=Path(td) / "out.wav")
            self.assertIsNotNone(raw)
            self.assertTrue((Path(td) / "out.wav").exists())
            self.assertEqual(apply_manifest_updates({"files": {"bad.json": {"sha256": "00", "url": "https://x"}}}, root=td), [])

        mgr = GlobalHotkeyManager(enabled=False)
        self.assertFalse(mgr.start())


if __name__ == "__main__":
    unittest.main()
