"""Game Coach AI 主入口。

支持模式：
- demo   : 无需游戏/显卡/API Key，直接模拟一局梦三国典型战术节点跑通全链路；
- live   : 外置屏幕实时抓屏（需要安装 .[vision] 依赖）。
"""

from __future__ import annotations

import argparse
import time

from adapters.m3guo.adapter import M3GuoAdapter
from adapters.m3guo.capture import ScreenCapturer
from brain.llm_client import FastLlmClient
from brain.match_summary import build_post_game_summary
from brain.memory_store import MemoryStore
from brain.persona_manager import PersonaManager
from brain.rag_sqlite import StrategyKnowledgeBase
from core.config import load_config
from core.events import GamePhase, GameStateSnapshot
from core.priority_queue import EventPriorityQueue
from core.state_machine import GameStateMachine
from ui_bridge.vtuber_client import VtuberBridgeClient
from voice.asr_client import DashScopeAsrClient
from voice.tts_client import TtsClient
from voice.win_mic import WindowsMicListener


def _build_tts(cfg) -> TtsClient:
    tts_cfg = cfg.tts
    api_key = str(tts_cfg.get("api_key") or cfg.llm.get("api_key") or "")
    return TtsClient(
        backend=str(tts_cfg.get("backend", "console")),
        cache_dir=str(tts_cfg.get("cache_dir", "voice/emergency_cache")),
        play_audio=bool(tts_cfg.get("play_audio", False)),
        api_key=api_key,
        tts_model=str(tts_cfg.get("model", "qwen3-tts-flash")),
    )


def _select_voice(personas: PersonaManager, tts: TtsClient) -> str:
    return personas.current.voice


def run_demo(persona_id: str | None = None) -> None:
    """模拟一局梦三国从开局对线 → 防 Gank → 刷钱 → BOSS → 推塔 → 击杀/死亡的全链路。"""
    cfg = load_config()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase()
    memory = MemoryStore()
    bridge = VtuberBridgeClient(enabled=False)
    tts = _build_tts(cfg)
    queue = EventPriorityQueue()
    fsm = GameStateMachine()
    adapter = M3GuoAdapter(rules_config=cfg.rules)

    def _on_phase(old: GamePhase, new: GamePhase) -> None:
        msg = bridge.sync_phase(new)
        print(f"[STATE] {old.value} -> {new.value} | 桌宠模式: {msg.payload['mode']}")

    fsm.on_change(_on_phase)
    fsm.transition_to(GamePhase.PRE_GAME)
    fsm.transition_to(GamePhase.IN_GAME)

    gank_count = 0
    boss_count = 0

    print(f"\n=== Demo 启动 | 游戏: 梦三国 | 人设: {personas.current.name} ({personas.current.id}) ===\n")

    demo_timeline = [
        ("00:20 开局对线抢 2", GameStateSnapshot(game="m3guo", timestamp=20, match_time_sec=20, phase=GamePhase.IN_GAME, player_hero="关羽", lane_enemy_hero="司马懿", gold=650)),
        ("03:45 对面中单消失 9s + 压线过深", GameStateSnapshot(game="m3guo", timestamp=225, match_time_sec=225, phase=GamePhase.IN_GAME, is_overextended=True, missing_enemies={"司马懿": 9.2}, gold=1200)),
        ("03:48 同事件冷却期（应被去重过滤）", GameStateSnapshot(game="m3guo", timestamp=228, match_time_sec=228, phase=GamePhase.IN_GAME, is_overextended=True, missing_enemies={"司马懿": 12.0}, gold=1220)),
        ("04:05 进入游走黄金期", GameStateSnapshot(game="m3guo", timestamp=245, match_time_sec=245, phase=GamePhase.IN_GAME, gold=1420)),
        ("05:10 经济突破 1800 关键装阈值", GameStateSnapshot(game="m3guo", timestamp=310, match_time_sec=310, phase=GamePhase.IN_GAME, gold=1860)),
        ("12:05 第一波 BOSS 刷新前 25 秒", GameStateSnapshot(game="m3guo", timestamp=725, match_time_sec=725, phase=GamePhase.IN_GAME, gold=2450)),
        ("13:15 拿到击杀", GameStateSnapshot(game="m3guo", timestamp=795, match_time_sec=795, phase=GamePhase.IN_GAME, kills=1, enemies_alive=4, gold=2850)),
        ("13:25 对面减员 2 人，推塔窗口", GameStateSnapshot(game="m3guo", timestamp=805, match_time_sec=805, phase=GamePhase.IN_GAME, kills=1, enemies_alive=3, hp_ratio=0.82, gold=2900)),
        ("17:05 炎魔刷新前 25 秒", GameStateSnapshot(game="m3guo", timestamp=1025, match_time_sec=1025, phase=GamePhase.IN_GAME, kills=1, enemies_alive=5, gold=3400)),
        ("18:02 连续阵亡 3 次（触发安慰话术）", GameStateSnapshot(game="m3guo", timestamp=1082, match_time_sec=1082, phase=GamePhase.IN_GAME, kills=1, deaths=3, death_streak=3, enemies_alive=5, gold=3500)),
    ]

    for label, snap in demo_timeline:
        print(f"--- [{label}] ---")
        events = adapter.process_snapshot(snap)
        for ev in events:
            accepted, should_interrupt = queue.push(ev, now=snap.timestamp)
            if accepted and should_interrupt:
                tts.cancel_current()
                bridge.push_interrupt()
                print("  [INTERRUPT] 触发 P0 高优打断！")
        while (pending := queue.pop()) is not None:
            if pending.event in {"gank_warning", "gank_danger_near"}:
                gank_count += 1
            elif pending.event == "boss_upcoming":
                boss_count += 1
            hints = kb.search("m3guo", pending.event.split("_")[0])
            out = llm.phrase_event(pending, strategy_hint=hints[0] if hints else "")
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)

    fsm.transition_to(GamePhase.POST_GAME)
    record, summary_out = build_post_game_summary(
        persona_id=personas.current.id,
        hero="关羽",
        kills=1,
        deaths=3,
        assists=2,
        gank_warnings=gank_count,
        boss_alerts=boss_count,
        result="loss",
    )
    memory.save_match(record)
    tts.speak(summary_out, voice_name=_select_voice(personas, tts))
    bridge.push_speech(summary_out)
    print(f"[MEMORY] {memory.build_player_context()}")
    memory.close()
    kb.close()
    print(f"\n=== Demo 结束 | 播报: {tts.synth_count + tts.cache_hits} 次 | 冷却丢弃: {queue.dropped_count} 次 | 桌宠消息: {len(bridge.history)} 条 | LLM 调用: {llm.call_count} 次 ===")


def run_live(persona_id: str | None = None) -> None:
    cfg = load_config()
    capturer = ScreenCapturer()
    adapter = M3GuoAdapter(
        roi_profile=str(cfg.vision.get("roi_profile", "default")),
        slow_interval_sec=float(cfg.vision.get("slow_interval_sec", 2.5)),
        rules_config=cfg.rules,
    )
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    tts = _build_tts(cfg)
    queue = EventPriorityQueue()
    interval = 1.0 / max(0.5, float(cfg.vision.get("fast_fps", 2.5)))

    print(f"实时模式已启动（按 Ctrl+C 停止）| 人设: {personas.current.name} | 采样间隔: {interval:.2f}s")
    try:
        while True:
            t0 = time.time()
            frame = capturer.grab()
            _, events = adapter.process_frame(frame, t0)
            for ev in events:
                accepted, should_interrupt = queue.push(ev, now=t0)
                if accepted and should_interrupt:
                    tts.cancel_current()
            while (pending := queue.pop()) is not None:
                out = llm.phrase_event(pending)
                tts.speak(out, voice_name=_select_voice(personas, tts))
            sleep_for = max(0.0, interval - (time.time() - t0))
            time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\n已停止实时模式。")


def run_chat(persona_id: str | None = None) -> None:
    """交互式命令行问答演练模式（模拟免提喊话、打断与人设切换）。"""
    cfg = load_config()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase()
    tts = _build_tts(cfg)
    bridge = VtuberBridgeClient(
        enabled=bool(cfg.ui_bridge.get("enabled", False)),
        ws_url=str(cfg.ui_bridge.get("ws_url", "ws://127.0.0.1:12393/client-ws")),
        protocol_mode=str(cfg.ui_bridge.get("protocol_mode", "open_llm_vtuber")),
    )
    bridge.connect()
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)

    switch_map = {
        "老哥": "bro",
        "bro": "bro",
        "教练": "coach",
        "coach": "coach",
        "陪玩": "companion",
        "companion": "companion",
    }

    print(f"\n=== 交互问答模式 | 游戏: 《梦三国 2》 | 当前人设: {personas.current.name} ({personas.current.id}) ===")
    print("提示：输入问题直接提问（如：炎魔怎么抢 / 出跳石还是红甲），输入「切换教练/老哥/陪玩」换人设，输入 quit 退出。\n")

    try:
        while True:
            try:
                user_text = input("你> ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text.lower() in {"quit", "exit", "q"}:
                break

            tts.cancel_current()
            bridge.push_interrupt()
            if "切换" in user_text:
                target = next((pid for kw, pid in switch_map.items() if kw in user_text.lower()), None)
                if target:
                    prof = personas.switch(target)
                    bridge.sync_persona(prof.id, prof.name, prof.voice)
                    print(f"[PERSONA] 已切换为：{prof.name} ({prof.id})")
                    continue

            hints = kb.search_query("m3guo", user_text)
            out = llm.answer_question(user_text, strategy_hints=hints, state_summary="娱乐模式对局中")
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
    finally:
        bridge.disconnect()
        kb.close()
        print("已退出交互问答模式。")


def run_mic(persona_id: str | None = None) -> None:
    """Windows 麦克风免提语音对话与打断模式。"""
    cfg = load_config()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase()
    tts = _build_tts(cfg)
    asr = DashScopeAsrClient(cfg.asr, fallback_api_key=str(cfg.llm.get("api_key") or ""))
    switch_map = {
        "老哥": "bro",
        "bro": "bro",
        "教练": "coach",
        "coach": "coach",
        "陪玩": "companion",
        "companion": "companion",
    }

    bridge = VtuberBridgeClient(
        enabled=bool(cfg.ui_bridge.get("enabled", False)),
        ws_url=str(cfg.ui_bridge.get("ws_url", "ws://127.0.0.1:12393/client-ws")),
        protocol_mode=str(cfg.ui_bridge.get("protocol_mode", "open_llm_vtuber")),
    )
    bridge.connect()
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)

    def _on_interrupt() -> None:
        tts.cancel_current()
        bridge.push_interrupt()

    def _on_transcript(text: str) -> None:
        print(f"你(语音)> {text}")
        if "切换" in text:
            target = next((pid for kw, pid in switch_map.items() if kw in text.lower()), None)
            if target:
                prof = personas.switch(target)
                bridge.sync_persona(prof.id, prof.name, prof.voice)
                print(f"[PERSONA] 已切换为：{prof.name} ({prof.id})")
                return
        hints = kb.search_query("m3guo", text)
        out = llm.answer_question(text, strategy_hints=hints, state_summary="娱乐模式对局中")
        tts.speak(out, voice_name=_select_voice(personas, tts))
        bridge.push_speech(out)

    listener = WindowsMicListener(
        asr_client=asr,
        on_interrupt=_on_interrupt,
        on_transcript=_on_transcript,
        vad_threshold=float(cfg.asr.get("vad_threshold", 0.025)),
        min_speech_ms=int(cfg.asr.get("min_speech_ms", 250)),
    )
    try:
        listener.run_forever()
    finally:
        bridge.disconnect()
        kb.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Game Coach AI - 《梦三国 2》Windows 实时战术教练与陪玩助手")
    parser.add_argument("--mode", choices=["demo", "chat", "mic", "live"], default="demo", help="运行模式")
    parser.add_argument("--persona", choices=["bro", "coach", "companion"], default=None, help="人设切换")
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo(args.persona)
    elif args.mode == "chat":
        run_chat(args.persona)
    elif args.mode == "mic":
        run_mic(args.persona)
    else:
        run_live(args.persona)


if __name__ == "__main__":
    main()
