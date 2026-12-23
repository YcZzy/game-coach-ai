"""Game Coach AI 主入口（薄编排层）。

支持模式：
- demo    : 无需游戏/显卡/API Key，模拟一局梦三国典型战术节点跑通全链路；
- chat    : 交互式命令行问答演练；
- mic     : Windows 麦克风免提/按住说话语音对话；
- live    : 外置屏幕实时抓屏（需要安装 .[vision] 依赖）；
- --doctor: 环境与就绪体检（零费用、不联网）；
- --setup : 启动本地设置向导网页（仅监听 127.0.0.1）。
"""

from __future__ import annotations

import argparse
import os
import threading
import time

from adapters.m3guo import ai_kb
from adapters.m3guo.adapter import M3GuoAdapter
from adapters.m3guo.capture import ScreenCapturer
from adapters.m3guo.hero_select import build_local_draft_advice, knowledge_hints
from adapters.m3guo.screen_state import ScreenState
from brain.llm_client import FastLlmClient
from brain.match_summary import (
    build_lifecycle_line,
    build_post_game_summary,
    save_dashboard,
    save_match_card,
)
from brain.memory_store import MemoryStore
from brain.persona_manager import PersonaManager
from brain.rag_sqlite import StrategyKnowledgeBase
from core.command_router import (
    CommandContext,
    answer_user_text,
    event_kb_query,
    live_state_summary as _live_state_summary,  # 兼容既有单测导入路径
    p0_has_specific_entity as _p0_has_specific_entity,  # 兼容既有单测导入路径
    sync_pet_status,
)
from core.config import load_config
from core.decision_log import DecisionLogger
from core.dynamic_timers import DynamicTimerManager
from core.events import EventPriority, GamePhase, GameStateSnapshot
from core.perf import (
    PerfMonitor,
    adaptive_capture_interval,
    enable_dpi_awareness,
    get_process_memory_mb,
    lower_process_priority,
    trim_process_memory,
)
from core.priority_queue import EventPriorityQueue
from core.setup_check import format_compact_hints, format_readiness_report, run_readiness_check
from core.speech_worker import AsyncSpeechWorker
from core.state_machine import GameStateMachine
from core.voice_commands import CoachControlState
from ui_bridge.local_pet import LocalPetProcess
from ui_bridge.vtuber_client import VtuberBridgeClient
from voice.asr_client import DashScopeAsrClient
from voice.echo_guard import should_ignore_transcript
from voice.tts_client import TtsClient
from voice.win_mic import WindowsMicListener, make_key_check

__all__ = ["_live_state_summary", "_p0_has_specific_entity", "run_demo", "run_chat", "run_mic", "run_live", "main"]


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
        p0_mode=str(tts_cfg.get("p0_mode", "cache_first")),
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


def _resolve_mic_trigger(cfg) -> tuple[str, object | None, str]:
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
        return f"[MIC] 语音对话已开启：按住 {ptt_key} 说话（随时可打断播报），松开后识别并回答（外放音乐/游戏台词不会误触发）。"
    return "[MIC] 语音对话已开启：免提自动识别（已启用人声门控过滤背景音乐；播报期间为防回声会自动静音麦克风，需打断请切到按住说话模式）。"


def _export_recaps(memory: MemoryStore, personas: PersonaManager, record: object | None = None, trend_ctx: str = "") -> None:
    try:
        if record is not None:
            card_path = save_match_card(record, persona_name=personas.current.name, trend_note=trend_ctx)
            print(f"[RECAP] 战报卡片已保存：{card_path}")
        save_dashboard(
            memory.recent_matches(limit=20),
            persona_name=personas.current.name,
            affinity=memory.get_persona_affinity(personas.current.id),
            highlights=memory.recent_highlights(limit=8, persona_id=personas.current.id),
        )
    except OSError as exc:
        print(f"[RECAP:WARN] 战报/看板保存失败: {exc}")


def _finalize_match_recap(
    *,
    adapter: M3GuoAdapter,
    personas: PersonaManager,
    llm: FastLlmClient,
    memory: MemoryStore,
    tts: TtsClient,
    bridge: VtuberBridgeClient,
    gank_count: int,
    boss_count: int,
    deaths_after_warning: int,
    timers_used: int,
    save_card: bool = True,
) -> tuple[object, str]:
    kills, deaths, assists = adapter.kda
    hero = adapter.player_hero or "未知英雄"
    result = adapter.consume_match_result()
    recent = memory.recent_matches(limit=5)
    record, summary_out = build_post_game_summary(
        persona_id=personas.current.id,
        hero=hero,
        kills=kills,
        deaths=deaths,
        assists=assists,
        gank_warnings=gank_count,
        boss_alerts=boss_count,
        result=result,
        deaths_after_warning=deaths_after_warning,
        key_items=adapter.owned_items,
        boss_timers_used=timers_used,
        recent_matches=recent,
    )
    trend_ctx = memory.build_player_context()
    summary_out = llm.summarize_match(
        hero=hero,
        kills=kills,
        deaths=deaths,
        assists=assists,
        result=result,
        gank_warnings=gank_count,
        deaths_after_warning=deaths_after_warning,
        boss_alerts=boss_count,
        base_output=summary_out,
        trend_context=trend_ctx,
        key_items=record.key_items,
    )
    record.summary = summary_out.text
    memory.save_match(record)
    memory.record_interaction(personas.current.id, kind="match", result=result)
    if save_card:
        _export_recaps(memory, personas, record=record, trend_ctx=trend_ctx)
    tts.speak(summary_out, voice_name=personas.current.voice)
    bridge.push_speech(summary_out)
    return record, result


def _drain_pet_events(pet: LocalPetProcess | None, ctx: CommandContext) -> None:
    if pet is None:
        return
    for ev in pet.poll_events():
        etype = str(ev.get("type", ""))
        if etype in {"command", "chat"}:
            txt = str(ev.get("text", "")).strip()
            if txt:
                print(f"你(桌宠)> {txt}")
                threading.Thread(
                    target=answer_user_text,
                    args=(txt, ctx),
                    name="pet-chat-worker",
                    daemon=True,
                ).start()
        elif etype == "poke":
            ctx.memory.record_interaction(ctx.personas.current.id, kind="chat")


def _start_live_mic(
    cfg,
    ctx: CommandContext,
    speech_worker: AsyncSpeechWorker,
) -> WindowsMicListener | None:
    if not bool(cfg.asr.get("enabled", False)):
        return None
    try:
        import sounddevice  # noqa: F401
    except ImportError as exc:
        print(f"[MIC:WARN] 未安装 sounddevice，语音对话未开启（仅保留游戏播报）: {exc}")
        return None
    asr = DashScopeAsrClient(cfg.asr, fallback_api_key=str(cfg.llm.get("api_key") or ""))
    if not asr.enabled:
        print("[MIC:WARN] ASR 未启用或未配置 API Key，语音对话未开启（仅保留游戏播报）。")
        return None

    def _on_mic_interrupt() -> None:
        speech_worker.clear()
        ctx.tts.cancel_current()
        ctx.bridge.push_interrupt()
        ctx.bridge.sync_mic_state("listening")

    def _on_mic_transcript(text: str) -> None:
        if should_ignore_transcript(text, ctx.tts.recent_texts(8.0)):
            print(f"[MIC] 忽略疑似回声/语气词：{text}")
            ctx.bridge.sync_mic_state("idle")
            return
        print(f"你(语音)> {text}")
        answer_user_text(text, ctx)

    trigger_mode, ptt_check, ptt_key = _resolve_mic_trigger(cfg)
    listener = WindowsMicListener(
        asr_client=asr,
        on_interrupt=_on_mic_interrupt,
        on_transcript=_on_mic_transcript,
        vad_threshold=float(cfg.asr.get("vad_threshold", 0.025)),
        min_speech_ms=int(cfg.asr.get("min_speech_ms", 250)),
        mute_check=lambda: ctx.tts.is_speaking(),
        trigger_mode=trigger_mode,
        ptt_check=ptt_check,
    )
    threading.Thread(target=listener.run_forever, name="m3guo-mic", daemon=True).start()
    print(_mic_status_line(trigger_mode, ptt_key))
    return listener


def run_demo(persona_id: str | None = None, *, live_api: bool = False) -> None:
    cfg = load_config()
    if not live_api:
        cfg.llm = {**cfg.llm, "enabled": False}
        cfg.tts = {**cfg.tts, "backend": "console", "play_audio": False}
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase(_kb_db_path(cfg))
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
        for ev in adapter.process_snapshot(snap):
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
            q_kw = event_kb_query(pending.event, snap.player_hero)
            hints = kb.search_query("m3guo", q_kw, limit=1)
            out = llm.phrase_event(pending, strategy_hint=hints[0] if hints else "")
            tts.speak(out, voice_name=personas.current.voice)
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
    tts.speak(summary_out, voice_name=personas.current.voice)
    bridge.push_speech(summary_out)
    print(f"[MEMORY] {memory.build_player_context()}")
    memory.close()
    kb.close()
    if pet is not None:
        pet.stop()
    print(f"\n=== Demo 结束 | 播报: {tts.synth_count + tts.cache_hits} 次 | 冷却丢弃: {queue.dropped_count} 次 | 桌宠消息: {len(bridge.history)} 条 | LLM 调用: {llm.call_count} 次 ===")


def run_live(persona_id: str | None = None) -> None:
    cfg = load_config()
    enable_dpi_awareness()
    perf_cfg = cfg.performance
    if bool(perf_cfg.get("low_priority", True)):
        lower_process_priority()
    roi_capture_enabled = bool(perf_cfg.get("roi_capture", True))
    idle_fps = float(perf_cfg.get("idle_fps", 0.4))
    draft_fps = float(perf_cfg.get("draft_fps", 0.6))
    trim_on_idle = bool(perf_cfg.get("trim_memory_on_idle", True))
    auto_calibrate_enabled = bool(cfg.vision.get("auto_calibrate", False))
    perf = PerfMonitor()
    decision_log = DecisionLogger()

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
        release_draft_memory=bool(perf_cfg.get("release_draft_memory", True)),
        frame_diff_skip=bool(perf_cfg.get("frame_diff_skip", True)),
    )
    adapter.start()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase(_kb_db_path(cfg))
    ai_kb.release_cache()
    memory = MemoryStore(_memory_db_path(cfg))
    tts = _build_tts(cfg)
    bridge = _build_bridge(cfg)
    queue = EventPriorityQueue(emergency_quiet_sec=10.0)
    control = CoachControlState()
    timers = DynamicTimerManager()
    speech_worker = AsyncSpeechWorker()
    speech_worker.start()
    fsm = GameStateMachine()
    fsm.on_change(lambda old, new: bridge.sync_phase(new))
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)
    ctx = CommandContext(
        control=control,
        timers=timers,
        personas=personas,
        llm=llm,
        kb=kb,
        memory=memory,
        bridge=bridge,
        tts=tts,
        adapter=adapter,
        perf=perf,
        decision_log=decision_log,
    )
    fast_fps = max(0.5, float(cfg.vision.get("fast_fps", 2.5)))
    gank_count = 0
    boss_count = 0
    deaths_after_warning = 0
    last_gank_ts = -999.0
    frames_captured = 0
    in_match = False
    last_status_sync_ts = 0.0
    was_hero_select = False
    last_draft_advice_key: tuple | None = None
    awaiting_result_backfill = False
    awaiting_lobby_farewell = False
    auto_cal_attempted = False
    start_ts = time.time()

    print(
        f"实时模式已启动（按 Ctrl+C 停止）| 人设: {personas.current.name} | "
        f"对局采样: {fast_fps:.1f}fps | 低内存模式: ON | 初始内存: {get_process_memory_mb():.0f}MB"
    )
    print("[LIVE] 自动检测对局：进入对局（识别到 HUD）才开始分析播报，对局结束后自动静默并做一次赛后复盘。")
    for hint in format_compact_hints(run_readiness_check(cfg=cfg)):
        print(hint)
    sync_pet_status(ctx, screen_label="待机")
    mic_listener = _start_live_mic(cfg, ctx, speech_worker)

    try:
        while True:
            t0 = time.time()
            _drain_pet_events(pet, ctx)

            use_roi_only = (
                in_match
                and roi_capture_enabled
                and not adapter.needs_slow_ocr_soon()
                and "minimap" in adapter.regions
                and "hp_bar" in adapter.regions
            )
            t_grab = time.perf_counter()
            try:
                if use_roi_only:
                    minimap_crop = capturer.grab_normalized_region(adapter.regions["minimap"])
                    hp_crop = capturer.grab_normalized_region(adapter.regions["hp_bar"])
                    frame = None
                else:
                    frame = capturer.grab()
                    minimap_crop = None
                    hp_crop = None
            except RuntimeError as exc:
                print(f"[LIVE:ERR] {exc}")
                return
            grab_ms = (time.perf_counter() - t_grab) * 1000.0

            if capturer.is_minimized or (frame is None and minimap_crop is None):
                perf.record_minimized_skip()
                interval = adaptive_capture_interval(
                    adapter.screen_state, in_match, fast_fps=fast_fps,
                    draft_fps=draft_fps, idle_fps=idle_fps, window_minimized=True,
                )
                time.sleep(max(0.2, interval))
                continue

            frames_captured += 1
            t_proc = time.perf_counter()
            if use_roi_only:
                snap, events = adapter.process_fast_regions(
                    minimap_crop=minimap_crop, hp_bar_crop=hp_crop, timestamp=t0,
                )
            else:
                snap, events = adapter.process_frame(frame, t0)
            proc_ms = (time.perf_counter() - t_proc) * 1000.0
            perf.record_frame(
                grab_ms=grab_ms, process_ms=proc_ms,
                roi_only=use_roi_only, skipped_static=adapter.last_frame_skipped_static,
            )

            # 首启无感自动标定：启用后若超过 30 秒仍未识别到对局 HUD，自动标定一次并热重载
            if (
                auto_calibrate_enabled
                and not auto_cal_attempted
                and not in_match
                and frame is not None
                and adapter.screen_state == ScreenState.UNKNOWN
                and (t0 - start_ts) >= 30.0
            ):
                auto_cal_attempted = True
                try:
                    from tools.auto_calibrate import auto_calibrate_live_frame

                    key, ui_mode, new_regions = auto_calibrate_live_frame(frame)
                    if new_regions:
                        adapter.reload_roi_profile(new_regions)
                        print(f"[CALIBRATE] 已自动完成首帧标定并热重载：{key}（{ui_mode}）")
                except Exception as exc:
                    print(f"[CALIBRATE:WARN] 自动标定失败（继续使用现有配置）: {exc}")

            if (t0 - last_status_sync_ts) >= 3.0:
                last_status_sync_ts = t0
                sync_pet_status(ctx, screen_label=adapter.screen_label)

            if snap.phase != GamePhase.IN_GAME:
                if in_match:
                    in_match = False
                    queue.clear()
                    speech_worker.clear()
                    tts.cancel_current()
                    bridge.push_interrupt()
                    fsm.transition_to(GamePhase.POST_GAME)
                    kills, deaths, assists = adapter.kda
                    hero_end = adapter.player_hero or "未知英雄"
                    _, ended_result = _finalize_match_recap(
                        adapter=adapter, personas=personas, llm=llm, memory=memory,
                        tts=tts, bridge=bridge, gank_count=gank_count, boss_count=boss_count,
                        deaths_after_warning=deaths_after_warning, timers_used=timers.recorded_count,
                    )
                    awaiting_result_backfill = ended_result == "unknown"
                    awaiting_lobby_farewell = True
                    print(
                        f"[MATCH] 对局结束（HUD 已消失），赛后复盘：{kills}/{deaths}/{assists} "
                        f"{hero_end}（结果：{ended_result}）；之后保持安静，等待下一局。"
                    )
                    adapter.reset()
                    queue.reset_cooldowns()
                    timers.clear()
                    gank_count = boss_count = deaths_after_warning = 0
                    last_gank_ts = -999.0
                    if trim_on_idle:
                        ai_kb.release_cache()
                        adapter.release_unused_memory()
                        trim_process_memory()
                elif awaiting_result_backfill:
                    late_result = adapter.last_match_result
                    if late_result in {"win", "loss", "draw"}:
                        adapter.consume_match_result()
                        if memory.update_latest_match_result(late_result, persona_id=personas.current.id):
                            awaiting_result_backfill = False
                            recent_one = memory.recent_matches(limit=1)
                            _export_recaps(
                                memory, personas,
                                record=recent_one[0] if recent_one else None,
                                trend_ctx=memory.build_player_context(),
                            )
                            print(f"[MATCH] 已从结算界面回填本局胜负：{late_result}")
                if awaiting_lobby_farewell and adapter.screen_state in {ScreenState.CITY, ScreenState.ROOM_WAIT}:
                    awaiting_lobby_farewell = False
                    farewell = build_lifecycle_line("lobby_return", persona_id=personas.current.id)
                    if farewell is not None and control.should_speak(farewell.priority, now=t0):
                        speech_worker.submit(lambda msg=farewell: (tts.speak(msg, voice_name=personas.current.voice), bridge.push_speech(msg)))

                if adapter.screen_state == ScreenState.HERO_SELECT:
                    was_hero_select = True
                    draft = adapter.draft_state
                    if draft is not None and draft.available:
                        key = draft.change_key()
                        if key != last_draft_advice_key:
                            last_draft_advice_key = key
                            summary_snap = draft.state_summary()
                            avail_snap = list(draft.available)
                            fallback_snap = build_local_draft_advice(draft)
                            hints_snap = knowledge_hints(draft)

                            def _do_draft() -> None:
                                gen = tts.current_generation()
                                out = llm.recommend_draft(
                                    summary_snap, avail_snap,
                                    fallback_text=fallback_snap, knowledge_text=hints_snap,
                                )
                                print(f"[DRAFT] 选人建议：{out.text}")
                                tts.speak(out, voice_name=personas.current.voice, expected_gen=gen)
                                bridge.push_speech(out)

                            speech_worker.submit(_do_draft)
                else:
                    if was_hero_select:
                        was_hero_select = False
                        if trim_on_idle:
                            ai_kb.release_cache()
                            adapter.release_unused_memory()
                            trim_process_memory()
                    last_draft_advice_key = None
                interval = adaptive_capture_interval(
                    adapter.screen_state, False, fast_fps=fast_fps, draft_fps=draft_fps, idle_fps=idle_fps,
                )
                time.sleep(max(0.0, interval - (time.time() - t0)))
                continue

            if not in_match:
                in_match = True
                awaiting_result_backfill = False
                awaiting_lobby_farewell = False
                if fsm.phase == GamePhase.POST_GAME:
                    fsm.transition_to(GamePhase.IDLE_DESKTOP)
                if fsm.phase == GamePhase.IDLE_DESKTOP:
                    fsm.transition_to(GamePhase.PRE_GAME)
                fsm.transition_to(GamePhase.IN_GAME)
                print("[MATCH] 检测到进入对局，开始实时分析播报（已启用 ROI-only 快通道）。")
                aff = memory.get_persona_affinity(personas.current.id)
                opening = build_lifecycle_line(
                    "match_start",
                    persona_id=personas.current.id,
                    recent_matches=memory.recent_matches(limit=2),
                    win_streak=aff["win_streak"],
                    lose_streak=aff["lose_streak"],
                )
                if opening is not None and control.should_speak(opening.priority, now=t0):
                    speech_worker.submit(lambda msg=opening: (tts.speak(msg, voice_name=personas.current.voice), bridge.push_speech(msg)))

            all_events = list(events) + timers.poll_due(now=t0)
            for ev in all_events:
                if not control.should_speak(ev.priority, now=t0):
                    decision_log.log(ev.event, priority=int(ev.priority), accepted=False, reason="muted_or_filtered", now=t0)
                    continue
                accepted, should_interrupt = queue.push(ev, now=t0)
                decision_log.log(ev.event, priority=int(ev.priority), accepted=accepted, reason="accepted" if accepted else "cooldown_or_quiet", now=t0)
                if accepted:
                    if ev.event == "player_death" and (t0 - last_gank_ts) <= 18.0:
                        deaths_after_warning += 1
                    if ev.event in {"gank_warning", "gank_danger_near"}:
                        gank_count += 1
                        last_gank_ts = t0
                    elif ev.event == "boss_upcoming":
                        boss_count += 1
                if accepted and should_interrupt:
                    speech_worker.clear()
                    tts.cancel_current()
                    bridge.push_interrupt()
            while (pending := queue.pop()) is not None:
                if not control.should_speak(pending.priority, now=t0):
                    continue
                if pending.priority == EventPriority.P0_EMERGENCY:
                    out = llm.phrase_event(pending, strategy_hint="")
                    control.set_last_spoken(out.text)
                    if tts.p0_mode == "hybrid" and _p0_has_specific_entity(pending) and tts.backend != "console":
                        tts.play_alert_chime()
                        bridge.push_speech(out)
                        p0_out = out
                        p0_gen = tts.current_generation()

                        def _do_p0_dynamic(msg=p0_out, gen=p0_gen) -> None:
                            if gen != tts.current_generation() or not control.should_speak(msg.priority):
                                return
                            # 等 0.14s 提示音自然播完（上限 0.35s），避免掐断刚响的提示音
                            tts.wait_until_idle(timeout_sec=0.35)
                            if gen != tts.current_generation() or not control.should_speak(msg.priority):
                                return
                            tts.speak(msg, voice_name=personas.current.voice, expected_gen=gen, skip_cache=True, interrupt=False)

                        speech_worker.submit(_do_p0_dynamic)
                    else:
                        tts.speak(out, voice_name=personas.current.voice)
                        bridge.push_speech(out)
                    continue

                ev_snap = pending
                kda_snap = adapter.kda
                hero_snap = adapter.player_hero or "未知英雄"
                expected_gen = tts.current_generation()

                def _do_speak(ev=ev_snap, kda=kda_snap, hero=hero_snap, gen=expected_gen) -> None:
                    if not control.should_speak(ev.priority):
                        return
                    hints = kb.search_query("m3guo", event_kb_query(ev.event, hero), limit=1)
                    if ev.event in {"item_advice", "farm_item_ready"} and ev.data.get("advice_text"):
                        print(f"[ITEM] {ev.data.get('advice_text')}")
                    mm, ss = divmod(int(adapter.match_time_sec), 60)
                    ctx_summary = (
                        f"英雄{hero}，时间{mm:02d}:{ss:02d}，KDA {kda[0]}/{kda[1]}/{kda[2]}，"
                        f"金币{adapter.gold}"
                    )
                    if adapter.enemy_heroes:
                        ctx_summary += f"，对面{'、'.join(adapter.enemy_heroes[:4])}"
                    notes = memory.get_persona_notes(personas.current.id)
                    recent_lines = tts.recent_texts(90.0)
                    t_llm = time.perf_counter()
                    out = llm.phrase_event(
                        ev,
                        strategy_hint=hints[0] if hints else "",
                        context_summary=ctx_summary,
                        recent_lines=recent_lines,
                        persona_notes=notes,
                    )
                    decision_log.log(
                        ev.event, priority=int(ev.priority), accepted=True,
                        reason="llm_ok" if out.used_llm else "template",
                        latency_ms=(time.perf_counter() - t_llm) * 1000.0,
                    )
                    if not control.should_speak(ev.priority) or gen != tts.current_generation():
                        return
                    control.set_last_spoken(out.text)
                    status = tts.speak(out, voice_name=personas.current.voice, expected_gen=gen, interrupt=False)
                    if status == "stale":
                        return
                    if ev.data.get("highlight"):
                        kills, deaths, assists = kda
                        memory.record_highlight(personas.current.id, hero, ev.event, out.text, f"{kills}/{deaths}/{assists}")
                        bridge.sync_highlight(ev.event, out.text)
                    else:
                        bridge.push_speech(out)

                speech_worker.submit(_do_speak)
            interval = adaptive_capture_interval(
                adapter.screen_state, True, fast_fps=fast_fps, draft_fps=draft_fps, idle_fps=idle_fps,
            )
            time.sleep(max(0.0, interval - (time.time() - t0)))
    except KeyboardInterrupt:
        print("\n已停止实时模式。")
    finally:
        speech_worker.stop()
        if mic_listener is not None:
            mic_listener.stop_worker()
        capturer.close()
        adapter.stop()
        if in_match and frames_captured > 0:
            fsm.transition_to(GamePhase.POST_GAME)
            _finalize_match_recap(
                adapter=adapter, personas=personas, llm=llm, memory=memory,
                tts=tts, bridge=bridge, gank_count=gank_count, boss_count=boss_count,
                deaths_after_warning=deaths_after_warning, timers_used=timers.recorded_count,
            )
        if pet is not None:
            pet.stop()
        bridge.disconnect()
        memory.close()
        kb.close()


def run_chat(persona_id: str | None = None) -> None:
    cfg = load_config()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase(_kb_db_path(cfg))
    ai_kb.release_cache()
    memory = MemoryStore(_memory_db_path(cfg))
    tts = _build_tts(cfg)
    bridge = _build_bridge(cfg)
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)
    ctx = CommandContext(
        control=CoachControlState(), timers=DynamicTimerManager(),
        personas=personas, llm=llm, kb=kb, memory=memory, bridge=bridge, tts=tts,
    )
    print(f"\n=== 交互问答模式 | 游戏: 《梦三国 2》 | 当前人设: {personas.current.name} ({personas.current.id}) ===")
    print("提示：输入问题直接提问（如：炎魔怎么抢 / 出跳石还是红甲），支持「安静一下 / 安静一分钟 / 只报危险 / 再说一遍 / 炎魔刚打完 / 我买了跳石 / 查看复盘 / 回顾高光 / 切换教练」，输入 quit 退出。\n")
    try:
        while True:
            _drain_pet_events(pet, ctx)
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
            answer_user_text(user_text, ctx)
    finally:
        if pet is not None:
            pet.stop()
        bridge.disconnect()
        memory.close()
        kb.close()
        print("已退出交互问答模式。")


def run_mic(persona_id: str | None = None) -> None:
    cfg = load_config()
    if bool(cfg.performance.get("low_priority", True)):
        lower_process_priority()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    kb = StrategyKnowledgeBase(_kb_db_path(cfg))
    ai_kb.release_cache()
    memory = MemoryStore(_memory_db_path(cfg))
    tts = _build_tts(cfg)
    asr = DashScopeAsrClient(cfg.asr, fallback_api_key=str(cfg.llm.get("api_key") or ""))
    if not asr.enabled:
        print("[ASR:WARN] asr.enabled=false 或未配置 DASHSCOPE_API_KEY，语音输入将只触发打断而无法转写文字。")
    bridge = _build_bridge(cfg)
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)
    ctx = CommandContext(
        control=CoachControlState(), timers=DynamicTimerManager(),
        personas=personas, llm=llm, kb=kb, memory=memory, bridge=bridge, tts=tts,
    )
    sync_pet_status(ctx, screen_label="语音")

    def _on_interrupt() -> None:
        tts.cancel_current()
        bridge.push_interrupt()
        bridge.sync_mic_state("listening")

    def _on_transcript(text: str) -> None:
        if should_ignore_transcript(text, tts.recent_texts(8.0)):
            print(f"[MIC] 忽略疑似回声/语气词：{text}")
            bridge.sync_mic_state("idle")
            return
        print(f"你(语音)> {text}")
        answer_user_text(text, ctx)

    trigger_mode, ptt_check, ptt_key = _resolve_mic_trigger(cfg)
    listener = WindowsMicListener(
        asr_client=asr, on_interrupt=_on_interrupt, on_transcript=_on_transcript,
        vad_threshold=float(cfg.asr.get("vad_threshold", 0.025)),
        min_speech_ms=int(cfg.asr.get("min_speech_ms", 250)),
        mute_check=lambda: tts.is_speaking(),
        trigger_mode=trigger_mode, ptt_check=ptt_check,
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
    parser.add_argument("--live-api", action="store_true", help="demo 模式下也调用真实云端 LLM/TTS（默认离线零费用）")
    parser.add_argument("--doctor", action="store_true", help="执行环境与推广就绪体检（零费用、不连网）")
    parser.add_argument("--setup", action="store_true", help="启动本地设置向导网页（仅监听 127.0.0.1）")
    parser.add_argument("--port", type=int, default=18765, help="--setup 模式的本地端口")
    args = parser.parse_args()

    if args.doctor:
        print(format_readiness_report(run_readiness_check()))
        return
    if args.setup:
        from core.settings_ui import run_settings_server

        run_settings_server(port=args.port)
        return
    if args.mode == "demo":
        run_demo(args.persona, live_api=args.live_api)
    elif args.mode == "chat":
        run_chat(args.persona)
    elif args.mode == "mic":
        run_mic(args.persona)
    else:
        run_live(args.persona)


if __name__ == "__main__":
    main()
