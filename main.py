"""Game Coach AI 主入口。

支持模式：
- demo   : 无需游戏/显卡/API Key，直接模拟一局梦三国典型战术节点跑通全链路；
- live   : 外置屏幕实时抓屏（需要安装 .[vision] 依赖）。
"""

from __future__ import annotations

import argparse
import os
import threading
import time

from adapters.m3guo.adapter import M3GuoAdapter
from adapters.m3guo.capture import ScreenCapturer
from adapters.m3guo.hero_select import build_local_draft_advice, knowledge_hints
from adapters.m3guo.screen_state import ScreenState
from brain.llm_client import FastLlmClient
from brain.match_summary import build_post_game_summary
from brain.memory_store import MemoryStore
from brain.persona_manager import PersonaManager
from brain.rag_sqlite import StrategyKnowledgeBase
from core.config import load_config
from core.events import GamePhase, GameStateSnapshot
from core.priority_queue import EventPriorityQueue
from core.state_machine import GameStateMachine
from ui_bridge.local_pet import LocalPetProcess
from ui_bridge.vtuber_client import VtuberBridgeClient
from voice.asr_client import DashScopeAsrClient
from voice.echo_guard import should_ignore_transcript
from voice.tts_client import TtsClient
from voice.win_mic import WindowsMicListener, make_key_check


def _build_tts(cfg) -> TtsClient:
    tts_cfg = cfg.tts
    api_key = str(tts_cfg.get("api_key") or cfg.llm.get("api_key") or os.environ.get("DASHSCOPE_API_KEY", ""))
    backend = str(tts_cfg.get("backend", "console"))
    play_audio = bool(tts_cfg.get("play_audio", False))
    if backend in {"dashscope", "dashscope_http"} and not api_key:
        print("[TTS:WARN] 未配置 DASHSCOPE_API_KEY，TTS 回退为 console 纯文字输出。")
        backend = "console"
        play_audio = False
    return TtsClient(
        backend=backend,
        cache_dir=str(tts_cfg.get("cache_dir", "voice/emergency_cache")),
        play_audio=play_audio,
        api_key=api_key,
        tts_model=str(tts_cfg.get("model", "qwen3-tts-flash")),
    )


def _build_bridge(cfg) -> VtuberBridgeClient:
    ui = cfg.ui_bridge
    return VtuberBridgeClient(
        enabled=bool(ui.get("enabled", False)),
        ws_url=str(ui.get("ws_url", "ws://127.0.0.1:12393/client-ws")),
        protocol_mode=str(ui.get("protocol_mode", "open_llm_vtuber")),
        reconnect_interval_sec=float(ui.get("reconnect_interval_sec", 10.0)),
    )


def _build_local_pet(cfg, bridge: VtuberBridgeClient) -> LocalPetProcess | None:
    """启动内置桌宠窗口并挂到桥接消息流上（不依赖外置 Open-LLM-VTuber）。"""
    if not bool(cfg.ui_bridge.get("local_pet", True)):
        return None
    pet = LocalPetProcess(enabled=True)
    if pet.start():
        bridge.add_listener(pet.handle)
        print("[PET] 内置桌宠已启动（屏幕右下角，可拖动，气泡会实时显示播报与回复）。")
        return pet
    return None


def _kb_db_path(cfg) -> str:
    return str(cfg.storage.get("kb_db") or "data/kb.db")


def _memory_db_path(cfg) -> str:
    return str(cfg.storage.get("memory_db") or "data/memory.db")


def _select_voice(personas: PersonaManager, tts: TtsClient) -> str:
    return personas.current.voice


def _resolve_mic_trigger(cfg) -> tuple[str, object | None, str]:
    """解析语音触发方式：vad（免提+人声门控）或 ptt（按住说话）。"""
    mode = str(cfg.asr.get("trigger_mode", "vad")).strip().lower()
    if mode != "ptt":
        return "vad", None, ""
    key_name = str(cfg.asr.get("ptt_key", "F8")).strip() or "F8"
    try:
        return "ptt", make_key_check(key_name), key_name
    except ValueError as exc:
        print(f"[MIC:WARN] {exc}，已退回免提自动识别模式。")
        return "vad", None, ""


def _mic_status_line(trigger_mode: str, ptt_key: str) -> str:
    if trigger_mode == "ptt":
        return f"[MIC] 语音对话已开启：按住 {ptt_key} 说话，松开后识别并回答（外放音乐/游戏台词不会误触发）。"
    return "[MIC] 语音对话已开启：直接说话即可提问（已启用背景音乐过滤；说话时会自动打断当前播报并回答）。"


def run_demo(persona_id: str | None = None) -> None:
    """模拟一局梦三国从开局对线 → 防 Gank → 刷钱 → BOSS → 推塔 → 击杀/死亡的全链路。"""
    cfg = load_config()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase(_kb_db_path(cfg))
    # Demo 是模拟对局，写内存库避免污染真实长期记忆
    memory = MemoryStore(":memory:")
    bridge = VtuberBridgeClient(enabled=False)
    tts = _build_tts(cfg)
    queue = EventPriorityQueue()
    fsm = GameStateMachine()
    pet = _build_local_pet(cfg, bridge)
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
    if pet is not None:
        pet.stop()
    print(f"\n=== Demo 结束 | 播报: {tts.synth_count + tts.cache_hits} 次 | 冷却丢弃: {queue.dropped_count} 次 | 桌宠消息: {len(bridge.history)} 条 | LLM 调用: {llm.call_count} 次 ===")


def _live_state_summary(adapter: M3GuoAdapter, suffix: str = "") -> str:
    """给语音问答提供当前界面 + 实时对局状态，让回答能结合实际状态。

    不在对局时（城镇挂机 / 房间等待 / 选英雄 / 结算）明确告知，避免 LLM 编造对局内情况。
    """
    try:
        if not adapter.in_match:
            draft = getattr(adapter, "draft_state", None)
            if getattr(adapter, "screen_state", None) == ScreenState.HERO_SELECT and draft is not None:
                parts = [
                    draft.state_summary(),
                    "玩家当前不在对局中：不要给出补兵/出装/团战等对局内指令，按当前选人界面如实回应",
                ]
                if suffix:
                    parts.append(suffix)
                return "；".join(parts)
            parts = [
                f"当前界面：{adapter.screen_label}",
                "玩家当前不在对局中：不要给出补兵/出装/团战等对局内指令，也不要假设有对局数据，按当前界面如实回应",
            ]
            if suffix:
                parts.append(suffix)
            return "；".join(parts)
        kills, deaths, assists = adapter.kda
        minute, second = divmod(int(adapter.match_time_sec), 60)
        parts = [
            f"当前界面：对局中（玩家英雄{adapter.player_hero or '未知'}）",
            f"KDA {kills}/{deaths}/{assists}",
            f"金币{adapter.gold}",
            f"时间{minute:02d}:{second:02d}",
        ]
        enemy_heroes = list(getattr(adapter, "enemy_heroes", []) or [])
        if enemy_heroes:
            parts.append(f"对面已识别英雄：{'、'.join(enemy_heroes[:5])}")
        try:
            advice = adapter.item_advice()
            parts.append(f"出装建议（按当前金币与阵容）：{advice.summary}")
        except Exception:
            pass
        try:
            from adapters.m3guo import ai_kb

            brief = ai_kb.hero_brief(adapter.player_hero or "", with_build=True, with_skills=True)
            if brief:
                parts.append(f"英雄资料（官方AI资料库）：{brief}")
        except Exception:
            pass
        if suffix:
            parts.append(suffix)
        return "；".join(parts)
    except Exception:
        return suffix


def run_live(persona_id: str | None = None) -> None:
    cfg = load_config()
    capture_mode = str(cfg.vision.get("capture_mode", "window")).lower()
    window_title = str(cfg.vision.get("window_title", "梦三国2")) if capture_mode == "window" else ""
    capturer = ScreenCapturer(
        monitor_index=int(cfg.vision.get("monitor_index", 1) or 1),
        window_title=window_title,
    )
    adapter = M3GuoAdapter(
        roi_profile=str(cfg.vision.get("roi_profile", "default")),
        slow_interval_sec=float(cfg.vision.get("slow_interval_sec", 2.5)),
        rules_config=cfg.rules,
        async_ocr=True,
    )
    adapter.start()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase(_kb_db_path(cfg))
    memory = MemoryStore(_memory_db_path(cfg))
    tts = _build_tts(cfg)
    bridge = _build_bridge(cfg)
    queue = EventPriorityQueue()
    fsm = GameStateMachine()
    fsm.on_change(lambda old, new: bridge.sync_phase(new))
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)
    interval = 1.0 / max(0.5, float(cfg.vision.get("fast_fps", 2.5)))
    gank_count = 0
    boss_count = 0
    frames_captured = 0
    in_match = False

    print(f"实时模式已启动（按 Ctrl+C 停止）| 人设: {personas.current.name} | 采样间隔: {interval:.2f}s")
    print("[LIVE] 自动检测对局：进入对局（识别到 HUD）才开始分析播报，对局结束后自动静默并做一次赛后复盘。")

    # 可选：在实时播报的同时接入麦克风语音对话（说话自动打断播报 → 云端 ASR → LLM 结合战况回答）
    mic_listener: WindowsMicListener | None = None
    if bool(cfg.asr.get("enabled", False)):
        try:
            import sounddevice  # noqa: F401
        except ImportError as exc:
            print(f"[MIC:WARN] 未安装 sounddevice，语音对话未开启（仅保留游戏播报）: {exc}")
        else:
            asr = DashScopeAsrClient(cfg.asr, fallback_api_key=str(cfg.llm.get("api_key") or ""))
            if not asr.enabled:
                print("[MIC:WARN] ASR 未启用或未配置 API Key，语音对话未开启（仅保留游戏播报）。")
            else:
                switch_map = {
                    "老哥": "bro",
                    "bro": "bro",
                    "教练": "coach",
                    "coach": "coach",
                    "陪玩": "companion",
                    "companion": "companion",
                }

                def _on_mic_interrupt() -> None:
                    tts.cancel_current()
                    bridge.push_interrupt()

                def _on_mic_transcript(text: str) -> None:
                    if should_ignore_transcript(text, tts.recent_texts(8.0)):
                        print(f"[MIC] 忽略疑似回声/语气词：{text}")
                        return
                    print(f"你(语音)> {text}")
                    if "切换" in text:
                        target = next((pid for kw, pid in switch_map.items() if kw in text.lower()), None)
                        if target:
                            prof = personas.switch(target)
                            bridge.sync_persona(prof.id, prof.name, prof.voice)
                            print(f"[PERSONA] 已切换为：{prof.name} ({prof.id})")
                            return
                    hints = kb.search_query("m3guo", text)
                    out = llm.answer_question(
                        text,
                        strategy_hints=hints,
                        state_summary=_live_state_summary(adapter, memory.build_player_context()),
                    )
                    tts.speak(out, voice_name=_select_voice(personas, tts))
                    bridge.push_speech(out)

                trigger_mode, ptt_check, ptt_key = _resolve_mic_trigger(cfg)
                mic_listener = WindowsMicListener(
                    asr_client=asr,
                    on_interrupt=_on_mic_interrupt,
                    on_transcript=_on_mic_transcript,
                    vad_threshold=float(cfg.asr.get("vad_threshold", 0.025)),
                    min_speech_ms=int(cfg.asr.get("min_speech_ms", 250)),
                    mute_check=lambda: tts.is_speaking(),
                    trigger_mode=trigger_mode,
                    ptt_check=ptt_check,
                )
                threading.Thread(
                    target=mic_listener.run_forever,
                    name="m3guo-mic",
                    daemon=True,
                ).start()
                print(_mic_status_line(trigger_mode, ptt_key))
    last_draft_advice_key: tuple | None = None
    try:
        while True:
            t0 = time.time()
            try:
                frame = capturer.grab()
            except RuntimeError as exc:
                print(f"[LIVE:ERR] {exc}")
                return
            frames_captured += 1
            snap, events = adapter.process_frame(frame, t0)

            if snap.phase != GamePhase.IN_GAME:
                if in_match:
                    # 对局结束：清空待播队列并停止当前播报，只做一次赛后复盘，之后保持安静等待下一局
                    in_match = False
                    queue.clear()
                    tts.cancel_current()
                    bridge.push_interrupt()
                    fsm.transition_to(GamePhase.POST_GAME)
                    kills, deaths, assists = adapter.kda
                    record, summary_out = build_post_game_summary(
                        persona_id=personas.current.id,
                        hero=adapter.player_hero or "未知英雄",
                        kills=kills,
                        deaths=deaths,
                        assists=assists,
                        gank_warnings=gank_count,
                        boss_alerts=boss_count,
                        result="unknown",
                    )
                    memory.save_match(record)
                    print(
                        f"[MATCH] 对局结束（HUD 已消失），赛后复盘：{kills}/{deaths}/{assists} "
                        f"{adapter.player_hero or '未知英雄'}；之后保持安静，等待下一局。"
                    )
                    tts.speak(summary_out, voice_name=_select_voice(personas, tts))
                    bridge.push_speech(summary_out)
                    adapter.reset()
                    queue.reset_cooldowns()
                    gank_count = 0
                    boss_count = 0
                # 选英雄阶段：禁用/选人发生变化时主动给一次英雄推荐（只从亮着头像的可选池里选）
                if adapter.screen_state == ScreenState.HERO_SELECT:
                    draft = adapter.draft_state
                    if draft is not None and draft.available:
                        key = draft.change_key()
                        if key != last_draft_advice_key:
                            last_draft_advice_key = key
                            out = llm.recommend_draft(
                                draft.state_summary(),
                                draft.available,
                                fallback_text=build_local_draft_advice(draft),
                                knowledge_text=knowledge_hints(draft),
                            )
                            print(f"[DRAFT] 选人建议：{out.text}")
                            tts.speak(out, voice_name=_select_voice(personas, tts))
                            bridge.push_speech(out)
                else:
                    last_draft_advice_key = None
                time.sleep(max(0.0, interval - (time.time() - t0)))
                continue

            if not in_match:
                in_match = True
                if fsm.phase == GamePhase.POST_GAME:
                    fsm.transition_to(GamePhase.IDLE_DESKTOP)
                if fsm.phase == GamePhase.IDLE_DESKTOP:
                    fsm.transition_to(GamePhase.PRE_GAME)
                fsm.transition_to(GamePhase.IN_GAME)
                print("[MATCH] 检测到进入对局，开始实时分析播报。")

            for ev in events:
                accepted, should_interrupt = queue.push(ev, now=t0)
                if accepted:
                    if ev.event in {"gank_warning", "gank_danger_near"}:
                        gank_count += 1
                    elif ev.event == "boss_upcoming":
                        boss_count += 1
                if accepted and should_interrupt:
                    tts.cancel_current()
                    bridge.push_interrupt()
            while (pending := queue.pop()) is not None:
                hints = kb.search("m3guo", pending.event.split("_")[0])
                if pending.event in {"item_advice", "farm_item_ready"} and pending.data.get("advice_text"):
                    print(f"[ITEM] {pending.data.get('advice_text')}")
                out = llm.phrase_event(pending, strategy_hint=hints[0] if hints else "")
                tts.speak(out, voice_name=_select_voice(personas, tts))
                bridge.push_speech(out)
            sleep_for = max(0.0, interval - (time.time() - t0))
            time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\n已停止实时模式。")
    finally:
        if mic_listener is not None:
            mic_listener.stop_worker()
        adapter.stop()
        if in_match and frames_captured > 0:
            fsm.transition_to(GamePhase.POST_GAME)
            kills, deaths, assists = adapter.kda
            record, summary_out = build_post_game_summary(
                persona_id=personas.current.id,
                hero=adapter.player_hero or "未知英雄",
                kills=kills,
                deaths=deaths,
                assists=assists,
                gank_warnings=gank_count,
                boss_alerts=boss_count,
                result="unknown",
            )
            memory.save_match(record)
            tts.speak(summary_out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(summary_out)
        if pet is not None:
            pet.stop()
        bridge.disconnect()
        memory.close()
        kb.close()


def run_chat(persona_id: str | None = None) -> None:
    """交互式命令行问答演练模式（模拟免提喊话、打断与人设切换）。"""
    cfg = load_config()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase(_kb_db_path(cfg))
    memory = MemoryStore(_memory_db_path(cfg))
    tts = _build_tts(cfg)
    bridge = _build_bridge(cfg)
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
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
            out = llm.answer_question(
                user_text,
                strategy_hints=hints,
                state_summary=f"娱乐模式对局中；{memory.build_player_context()}",
            )
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
    finally:
        if pet is not None:
            pet.stop()
        bridge.disconnect()
        memory.close()
        kb.close()
        print("已退出交互问答模式。")


def run_mic(persona_id: str | None = None) -> None:
    """Windows 麦克风免提语音对话与打断模式。"""
    cfg = load_config()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase(_kb_db_path(cfg))
    memory = MemoryStore(_memory_db_path(cfg))
    tts = _build_tts(cfg)
    asr = DashScopeAsrClient(cfg.asr, fallback_api_key=str(cfg.llm.get("api_key") or ""))
    if not asr.enabled:
        print("[ASR:WARN] asr.enabled=false 或未配置 DASHSCOPE_API_KEY，语音输入将只触发打断而无法转写文字。")
    switch_map = {
        "老哥": "bro",
        "bro": "bro",
        "教练": "coach",
        "coach": "coach",
        "陪玩": "companion",
        "companion": "companion",
    }

    bridge = _build_bridge(cfg)
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)

    def _on_interrupt() -> None:
        tts.cancel_current()
        bridge.push_interrupt()

    def _on_transcript(text: str) -> None:
        if should_ignore_transcript(text, tts.recent_texts(8.0)):
            print(f"[MIC] 忽略疑似回声/语气词：{text}")
            return
        print(f"你(语音)> {text}")
        if "切换" in text:
            target = next((pid for kw, pid in switch_map.items() if kw in text.lower()), None)
            if target:
                prof = personas.switch(target)
                bridge.sync_persona(prof.id, prof.name, prof.voice)
                print(f"[PERSONA] 已切换为：{prof.name} ({prof.id})")
                return
        hints = kb.search_query("m3guo", text)
        out = llm.answer_question(
            text,
            strategy_hints=hints,
            state_summary=f"娱乐模式对局中；{memory.build_player_context()}",
        )
        tts.speak(out, voice_name=_select_voice(personas, tts))
        bridge.push_speech(out)

    trigger_mode, ptt_check, ptt_key = _resolve_mic_trigger(cfg)
    listener = WindowsMicListener(
        asr_client=asr,
        on_interrupt=_on_interrupt,
        on_transcript=_on_transcript,
        vad_threshold=float(cfg.asr.get("vad_threshold", 0.025)),
        min_speech_ms=int(cfg.asr.get("min_speech_ms", 250)),
        mute_check=lambda: tts.is_speaking(),
        trigger_mode=trigger_mode,
        ptt_check=ptt_check,
    )
    print(_mic_status_line(trigger_mode, ptt_key))
    try:
        listener.run_forever()
    finally:
        if pet is not None:
            pet.stop()
        bridge.disconnect()
        memory.close()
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
