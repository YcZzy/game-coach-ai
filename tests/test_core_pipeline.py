"""核心链路单元测试（纯标准库 unittest，无额外依赖也可运行）。"""

from __future__ import annotations

import unittest

from adapters.m3guo.capture import list_roi_profiles, load_roi_profile, save_roi_profile
from adapters.m3guo.minimap_tracker import MinimapTracker
from adapters.m3guo.ocr_reader import parse_gold, parse_kda, parse_match_clock
from adapters.m3guo.rules import M3GuoRuleEngine
from brain.llm_client import FastLlmClient
from brain.match_summary import build_post_game_summary
from brain.memory_store import MemoryStore
from brain.persona_manager import PersonaManager
from brain.rag_sqlite import StrategyKnowledgeBase
from core.events import EventPriority, GameEvent, GamePhase, GameStateSnapshot
from core.priority_queue import EventPriorityQueue
from core.state_machine import GameStateMachine
from tools.auto_calibrate import clamp_region, normalize_profile_key, parse_vlm_calibration_json
from ui_bridge.vtuber_client import VtuberBridgeClient
from voice.asr_client import DashScopeAsrClient, pcm_to_wav_bytes
from voice.tts_client import TtsClient
from voice.vad_asr import VoiceInputController, compute_pcm_rms, is_speech_active
from voice.win_mic import WindowsMicListener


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

    def test_ocr_parsers(self) -> None:
        self.assertEqual(parse_match_clock("12:34"), 754.0)
        self.assertEqual(parse_kda("5 / 2 / 7"), (5, 2, 7))
        self.assertEqual(parse_gold("2,450"), 2450)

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

    def test_windows_mic_and_pcm_to_wav(self) -> None:
        import struct

        # 30ms @ 16kHz = 480 samples
        silent = struct.pack("<480h", *([0] * 480))
        loud = struct.pack("<480h", *([6000] * 480))
        wav = pcm_to_wav_bytes(loud, sample_rate=16000, channels=1)
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertIn(b"WAVE", wav[:16])

        asr = DashScopeAsrClient({"enabled": False})
        self.assertEqual(asr.transcribe_wav(wav), "")

        interrupted = []
        mic = WindowsMicListener(
            asr_client=asr,
            on_interrupt=lambda: interrupted.append(True),
            silence_frames_to_end=2,
            pre_roll_frames=2,
            min_speech_ms=250,
        )
        # 短噪音（仅 1 帧 30ms）必须被丢弃
        self.assertIsNone(mic.process_frame(loud))
        self.assertEqual(len(interrupted), 1)
        self.assertIsNone(mic.process_frame(silent))
        self.assertIsNone(mic.process_frame(silent))
        self.assertEqual(mic.dropped_short_count, 1)
        self.assertEqual(mic.submitted_count, 0)

        # 足够长的有效语音（>= 250ms）应进入转写提交
        mic.process_frame(silent)  # pre-roll
        for _ in range(10):
            mic.process_frame(loud)
        mic.process_frame(silent)
        mic.process_frame(silent)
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


if __name__ == "__main__":
    unittest.main()
