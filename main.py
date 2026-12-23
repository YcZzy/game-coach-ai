"""Game Coach AI 主入口。

支持模式：
- demo   : 无需游戏/显卡/API Key，直接模拟一局梦三国典型战术节点跑通全链路；
- live   : 外置屏幕实时抓屏（需要安装 .[vision] 依赖）。
"""

from __future__ import annotations

import argparse
import os
import queue as stdlib_queue
import threading
import time

from adapters.m3guo import ai_kb
from adapters.m3guo.adapter import M3GuoAdapter
from adapters.m3guo.capture import ScreenCapturer
from adapters.m3guo.hero_select import build_local_draft_advice, knowledge_hints
from adapters.m3guo.screen_state import ScreenState
from brain.llm_client import FastLlmClient
from brain.match_summary import build_post_game_summary, save_match_card
from brain.memory_store import MemoryStore
from brain.persona_manager import PersonaManager
from brain.rag_sqlite import StrategyKnowledgeBase
from core.config import load_config
from core.dynamic_timers import DynamicTimerManager
from core.events import EventPriority, GamePhase, GameStateSnapshot, PersonaOutput
from core.perf import (
    PerfMonitor,
    adaptive_capture_interval,
    get_process_memory_mb,
    lower_process_priority,
    trim_process_memory,
)
from core.priority_queue import EventPriorityQueue
from core.setup_check import format_compact_hints, format_readiness_report, run_readiness_check
from core.state_machine import GameStateMachine
from core.voice_commands import CoachControlState, parse_voice_command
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


def _p0_has_specific_entity(ev: object) -> bool:
    """判断 P0 事件是否携带了具体识别出的敌方英雄名（排除“对面1号”等占位标签）。"""
    data = getattr(ev, "data", None) or {}
    ev_name = str(getattr(ev, "event", ""))
    candidates: list[str] = []
    if ev_name == "gank_danger_near":
        candidates.extend(str(x) for x in (data.get("enemies") or []))
    elif ev_name == "gank_warning":
        missing = str(data.get("missing") or "")
        if missing:
            candidates.append(missing)
    for raw in candidates:
        clean = raw.replace("对面", "").strip()
        if clean and "号" not in clean and clean not in {"有人", "敌人", "敌方", "unknown"}:
            return True
    return False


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
    """统一的赛后复盘结算（支持胜负回填、历史趋势、LLM 润色与 HTML 战报卡片）。"""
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
        try:
            card_path = save_match_card(record, persona_name=personas.current.name, trend_note=trend_ctx)
            print(f"[RECAP] 战报卡片已保存：{card_path}")
        except OSError as exc:
            print(f"[RECAP:WARN] 战报卡片保存失败: {exc}")
    tts.speak(summary_out, voice_name=_select_voice(personas, tts))
    bridge.push_speech(summary_out)
    return record, result


def _mic_status_line(trigger_mode: str, ptt_key: str) -> str:
    if trigger_mode == "ptt":
        return f"[MIC] 语音对话已开启：按住 {ptt_key} 说话，松开后识别并回答（外放音乐/游戏台词不会误触发）。"
    return "[MIC] 语音对话已开启：直接说话即可提问（已启用背景音乐过滤；说话时会自动打断当前播报并回答）。"


class _AsyncSpeechWorker:
    """后台异步播报线程：把 P1–P3 的 LLM 润色与云端 TTS 下载移出实时抓屏主循环。"""

    def __init__(self, max_pending: int = 4) -> None:
        self._tasks: stdlib_queue.Queue[tuple[int, object] | None] = stdlib_queue.Queue(maxsize=max(1, max_pending))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gen = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="m3guo-speech-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.clear()
        try:
            self._tasks.put_nowait(None)
        except stdlib_queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def clear(self) -> int:
        with self._lock:
            self._gen += 1
            cur_gen = self._gen
        while True:
            try:
                self._tasks.get_nowait()
            except stdlib_queue.Empty:
                break
        return cur_gen

    def submit(self, fn: object) -> None:
        with self._lock:
            gen = self._gen
        item = (gen, fn)
        try:
            self._tasks.put_nowait(item)
        except stdlib_queue.Full:
            # 队列满时丢弃最旧一条，保证新战术信息优先
            try:
                self._tasks.get_nowait()
            except stdlib_queue.Empty:
                pass
            try:
                self._tasks.put_nowait(item)
            except stdlib_queue.Full:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._tasks.get(timeout=0.3)
            except stdlib_queue.Empty:
                continue
            if item is None:
                break
            gen, fn = item
            with self._lock:
                if gen != self._gen:
                    continue
            try:
                if callable(fn):
                    fn()
            except Exception as exc:
                print(f"[SPEECH:WARN] 后台播报任务失败: {exc}")


def run_demo(persona_id: str | None = None, *, live_api: bool = False) -> None:
    """模拟一局梦三国从开局对线 → 防 Gank → 刷钱 → BOSS → 推塔 → 击杀/死亡的全链路。

    默认强制离线模式（不调云端 LLM/TTS、不扣费不外放）；传 live_api=True 才使用真实云端接口。
    """
    cfg = load_config()
    if not live_api:
        cfg.llm = {**cfg.llm, "enabled": False}
        cfg.tts = {**cfg.tts, "backend": "console", "play_audio": False}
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


def _verbosity_label(prio: EventPriority) -> str:
    if prio == EventPriority.P0_EMERGENCY:
        return "danger_only"
    if prio == EventPriority.P1_OBJECTIVE:
        return "concise"
    return "full"


def _sync_pet_status(
    bridge: VtuberBridgeClient,
    *,
    control: CoachControlState,
    timers: DynamicTimerManager,
    screen_label: str = "待机",
    perf: PerfMonitor | None = None,
) -> None:
    timer_text = timers.summary().replace("动态计时：", "").split("、", 1)[0]
    ram_mb = get_process_memory_mb() if perf is None else perf.snapshot()["ram_mb"]
    bridge.sync_status(
        screen_label=screen_label,
        muted=control.is_muted(),
        verbosity=_verbosity_label(control.max_priority),
        timer_text=timer_text,
        ram_mb=ram_mb,
    )


def _handle_control_or_timer(
    text: str,
    *,
    control: CoachControlState,
    timers: DynamicTimerManager,
    personas: PersonaManager,
    bridge: VtuberBridgeClient,
    tts: TtsClient,
    adapter: M3GuoAdapter | None = None,
    memory: MemoryStore | None = None,
    perf: PerfMonitor | None = None,
    llm: FastLlmClient | None = None,
) -> bool:
    """处理免手控制指令、鹅次元风格交互指令与动态记时；已处理返回 True，普通问答返回 False。"""
    cmd = parse_voice_command(text)
    if cmd is not None:
        if cmd.kind == "switch_persona":
            prof = personas.switch(cmd.value)
            if llm is not None:
                llm.clear_history()
            bridge.sync_persona(prof.id, prof.name, prof.voice)
            print(f"[PERSONA] 已切换为：{prof.name} ({prof.id})")
            out = PersonaOutput(
                text=f"你好呀，现在是{prof.name}陪你开黑！",
                emotion="playful" if prof.id == "companion" else "calm",
                intensity=0.6,
                priority=EventPriority.P2_ADVICE,
                source_event="switch_persona",
            )
            control.set_last_spoken(out.text)
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
            return True
        if cmd.kind == "mute":
            control.mute_for(cmd.seconds)
            msg = f"好的，安静 {int(cmd.seconds)} 秒，需要时叫我恢复播报。"
            print(f"[CTRL] {msg}")
            _sync_pet_status(bridge, control=control, timers=timers, perf=perf)
            return True
        if cmd.kind == "unmute":
            control.unmute()
            out = PersonaOutput(text="收到，恢复播报啦！", emotion="calm", intensity=0.5, priority=EventPriority.P2_ADVICE, source_event="control")
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
            _sync_pet_status(bridge, control=control, timers=timers, perf=perf)
            return True
        if cmd.kind == "verbosity" and cmd.max_priority is not None:
            control.set_max_priority(cmd.max_priority)
            labels = {"danger_only": "只报危险", "concise": "精简播报", "full": "全部播报"}
            out = PersonaOutput(
                text=f"好的，已切换为{labels.get(cmd.value, '正常')}模式。",
                emotion="calm",
                intensity=0.5,
                priority=EventPriority.P2_ADVICE,
                source_event="control",
            )
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
            _sync_pet_status(bridge, control=control, timers=timers, perf=perf)
            return True
        if cmd.kind == "replay":
            last = control.last_spoken
            if last:
                out = PersonaOutput(text=f"刚说的是：{last}", emotion="calm", intensity=0.6, priority=EventPriority.P2_ADVICE, source_event="replay")
                tts.speak(out, voice_name=_select_voice(personas, tts))
                bridge.push_speech(out)
            else:
                print("[CTRL] 还没有可重播的上一句话。")
            return True
        if cmd.kind == "status":
            brief = perf.format_brief() if perf is not None else f"内存约 {get_process_memory_mb():.0f}MB"
            timer_ctx = timers.summary()
            msg = f"当前运行轻快，{brief}" + (f"；{timer_ctx}" if timer_ctx else "")
            print(f"[PERF] {msg}")
            out = PersonaOutput(text=msg, emotion="calm", intensity=0.45, priority=EventPriority.P2_ADVICE, source_event="status")
            control.set_last_spoken(out.text)
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
            return True
        if cmd.kind == "highlights":
            moments = memory.recent_highlights(limit=3, persona_id=personas.current.id) if memory is not None else []
            if moments:
                msg = "最近高光：" + "；".join(f"{m.hero}·{m.text}" for m in moments)
                emotion = "highlight"
            else:
                msg = "暂时还没记到高光时刻，这把打个多杀我帮你存起来！"
                emotion = "calm"
            out = PersonaOutput(text=msg, emotion=emotion, intensity=0.65, priority=EventPriority.P3_EMOTION, source_event="highlights")
            control.set_last_spoken(out.text)
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
            return True
        if cmd.kind == "recap":
            recent = memory.recent_matches(limit=1) if memory is not None else []
            if recent:
                msg = recent[0].summary
                emotion = "calm"
            else:
                msg = "还没有记录到对局复盘，打完一局我会自动帮你生成战报卡片！"
                emotion = "calm"
            out = PersonaOutput(text=msg, emotion=emotion, intensity=0.6, priority=EventPriority.P2_ADVICE, source_event="recap")
            control.set_last_spoken(out.text)
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
            return True
        if cmd.kind == "set_preference":
            if memory is not None:
                memory.set_persona_note(personas.current.id, cmd.note_key or "偏好", cmd.value)
            out = PersonaOutput(
                text=f"记好啦，{cmd.note_key or '偏好'}是{cmd.value}，我会一直记着！",
                emotion="comfort" if personas.current.id == "companion" else "calm",
                intensity=0.55,
                priority=EventPriority.P2_ADVICE,
                source_event="memory_note",
            )
            control.set_last_spoken(out.text)
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
            return True
        if cmd.kind == "pet_toggle":
            collapsed = cmd.value == "collapse"
            bridge.sync_pet_visibility(collapsed)
            print(f"[PET] {'已收起桌宠' if collapsed else '已展开桌宠'}。")
            return True
        if cmd.kind == "item_owned":
            item_name = adapter.mark_item_owned(cmd.value) if adapter is not None else cmd.value
            out = PersonaOutput(
                text=f"记下了，已买{item_name}，后面帮你看下一件！",
                emotion="calm",
                intensity=0.5,
                priority=EventPriority.P2_ADVICE,
                source_event="item_owned",
            )
            control.set_last_spoken(out.text)
            tts.speak(out, voice_name=_select_voice(personas, tts))
            bridge.push_speech(out)
            return True

    timer = timers.try_record_from_text(text)
    if timer is not None:
        remain = max(1, int(round(timer.due_at - time.time())))
        out = PersonaOutput(
            text=f"记下了！{timer.label}大约 {remain} 秒后刷新，快到点我提醒你。",
            emotion="calm",
            intensity=0.6,
            priority=EventPriority.P2_ADVICE,
            source_event="dynamic_timer",
        )
        control.set_last_spoken(out.text)
        tts.speak(out, voice_name=_select_voice(personas, tts))
        bridge.push_speech(out)
        _sync_pet_status(bridge, control=control, timers=timers, perf=perf)
        return True
    return False


def _answer_user_text(
    text: str,
    *,
    control: CoachControlState,
    timers: DynamicTimerManager,
    personas: PersonaManager,
    llm: FastLlmClient,
    kb: StrategyKnowledgeBase,
    memory: MemoryStore,
    bridge: VtuberBridgeClient,
    tts: TtsClient,
    adapter: M3GuoAdapter | None = None,
    perf: PerfMonitor | None = None,
    fallback_state: str = "娱乐模式对局中",
) -> None:
    """统一处理玩家文字/语音/桌宠提问或指令。"""
    if _handle_control_or_timer(
        text,
        control=control,
        timers=timers,
        personas=personas,
        bridge=bridge,
        tts=tts,
        adapter=adapter,
        memory=memory,
        perf=perf,
        llm=llm,
    ):
        return
    bridge.sync_mic_state("thinking")
    hints = kb.search_query("m3guo", text)
    timer_ctx = timers.summary()
    persona_ctx = memory.build_persona_context(personas.current.id)
    extra_ctx = "；".join(x for x in (persona_ctx, timer_ctx) if x)
    state_summary = _live_state_summary(adapter, extra_ctx) if adapter is not None else "；".join(x for x in (fallback_state, extra_ctx) if x)
    out = llm.answer_question(text, strategy_hints=hints, state_summary=state_summary)
    memory.record_interaction(personas.current.id, kind="chat")
    control.set_last_spoken(out.text)
    tts.speak(out, voice_name=_select_voice(personas, tts))
    bridge.push_speech(out)
    bridge.sync_mic_state("idle")


def _drain_pet_events(
    pet: LocalPetProcess | None,
    *,
    control: CoachControlState,
    timers: DynamicTimerManager,
    personas: PersonaManager,
    llm: FastLlmClient,
    kb: StrategyKnowledgeBase,
    memory: MemoryStore,
    bridge: VtuberBridgeClient,
    tts: TtsClient,
    adapter: M3GuoAdapter | None = None,
    perf: PerfMonitor | None = None,
) -> None:
    """消费内置桌宠发回的双向互动事件（快捷菜单/聊天输入/戳一戳）。"""
    if pet is None:
        return
    for ev in pet.poll_events():
        etype = str(ev.get("type", ""))
        if etype in {"command", "chat"}:
            txt = str(ev.get("text", "")).strip()
            if txt:
                print(f"你(桌宠)> {txt}")
                threading.Thread(
                    target=_answer_user_text,
                    args=(txt,),
                    kwargs={
                        "control": control,
                        "timers": timers,
                        "personas": personas,
                        "llm": llm,
                        "kb": kb,
                        "memory": memory,
                        "bridge": bridge,
                        "tts": tts,
                        "adapter": adapter,
                        "perf": perf,
                    },
                    name="pet-chat-worker",
                    daemon=True,
                ).start()
        elif etype == "poke":
            memory.record_interaction(personas.current.id, kind="chat")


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
    perf_cfg = cfg.performance
    if bool(perf_cfg.get("low_priority", True)):
        lower_process_priority()
    roi_capture_enabled = bool(perf_cfg.get("roi_capture", True))
    idle_fps = float(perf_cfg.get("idle_fps", 0.4))
    draft_fps = float(perf_cfg.get("draft_fps", 0.6))
    trim_on_idle = bool(perf_cfg.get("trim_memory_on_idle", True))
    perf = PerfMonitor()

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
    # 启动同步进 SQLite 后立即释放 ~10-18MB 原始 JSON 字典（后续需要时自动按需重加载）
    ai_kb.release_cache()
    memory = MemoryStore(_memory_db_path(cfg))
    tts = _build_tts(cfg)
    bridge = _build_bridge(cfg)
    queue = EventPriorityQueue(emergency_quiet_sec=10.0)
    control = CoachControlState()
    timers = DynamicTimerManager()
    speech_worker = _AsyncSpeechWorker()
    speech_worker.start()
    fsm = GameStateMachine()
    fsm.on_change(lambda old, new: bridge.sync_phase(new))
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)
    fast_fps = max(0.5, float(cfg.vision.get("fast_fps", 2.5)))
    gank_count = 0
    boss_count = 0
    deaths_after_warning = 0
    last_gank_ts = -999.0
    frames_captured = 0
    in_match = False
    last_status_sync_ts = 0.0
    was_hero_select = False

    print(
        f"实时模式已启动（按 Ctrl+C 停止）| 人设: {personas.current.name} | "
        f"对局采样: {fast_fps:.1f}fps | 低内存模式: ON | 初始内存: {get_process_memory_mb():.0f}MB"
    )
    print("[LIVE] 自动检测对局：进入对局（识别到 HUD）才开始分析播报，对局结束后自动静默并做一次赛后复盘。")
    for hint in format_compact_hints(run_readiness_check(cfg=cfg)):
        print(hint)
    _sync_pet_status(bridge, control=control, timers=timers, screen_label="待机", perf=perf)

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
                def _on_mic_interrupt() -> None:
                    speech_worker.clear()
                    tts.cancel_current()
                    bridge.push_interrupt()
                    bridge.sync_mic_state("listening")

                def _on_mic_transcript(text: str) -> None:
                    if should_ignore_transcript(text, tts.recent_texts(8.0)):
                        print(f"[MIC] 忽略疑似回声/语气词：{text}")
                        bridge.sync_mic_state("idle")
                        return
                    print(f"你(语音)> {text}")
                    _answer_user_text(
                        text,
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
                    )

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
    awaiting_result_backfill = False
    try:
        while True:
            t0 = time.time()
            _drain_pet_events(
                pet,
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
            )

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

            # 游戏窗口最小化：完全跳过识别并进入低频休眠（几乎 0% CPU）
            if capturer.is_minimized or (frame is None and minimap_crop is None):
                perf.record_minimized_skip()
                interval = adaptive_capture_interval(
                    adapter.screen_state,
                    in_match,
                    fast_fps=fast_fps,
                    draft_fps=draft_fps,
                    idle_fps=idle_fps,
                    window_minimized=True,
                )
                time.sleep(max(0.2, interval))
                continue

            frames_captured += 1
            t_proc = time.perf_counter()
            if use_roi_only:
                snap, events = adapter.process_fast_regions(
                    minimap_crop=minimap_crop,
                    hp_bar_crop=hp_crop,
                    timestamp=t0,
                )
            else:
                snap, events = adapter.process_frame(frame, t0)
            proc_ms = (time.perf_counter() - t_proc) * 1000.0
            perf.record_frame(
                grab_ms=grab_ms,
                process_ms=proc_ms,
                roi_only=use_roi_only,
                skipped_static=adapter.last_frame_skipped_static,
            )

            # 定期刷新桌宠状态胶囊（低频每 3 秒一次，零性能浪费）
            if (t0 - last_status_sync_ts) >= 3.0:
                last_status_sync_ts = t0
                _sync_pet_status(
                    bridge,
                    control=control,
                    timers=timers,
                    screen_label=adapter.screen_label,
                    perf=perf,
                )

            if snap.phase != GamePhase.IN_GAME:
                if in_match:
                    # 对局结束：清空待播队列并停止当前播报，只做一次赛后复盘，之后保持安静等待下一局
                    in_match = False
                    queue.clear()
                    speech_worker.clear()
                    tts.cancel_current()
                    bridge.push_interrupt()
                    fsm.transition_to(GamePhase.POST_GAME)
                    kills, deaths, assists = adapter.kda
                    hero_end = adapter.player_hero or "未知英雄"
                    _, ended_result = _finalize_match_recap(
                        adapter=adapter,
                        personas=personas,
                        llm=llm,
                        memory=memory,
                        tts=tts,
                        bridge=bridge,
                        gank_count=gank_count,
                        boss_count=boss_count,
                        deaths_after_warning=deaths_after_warning,
                        timers_used=timers.recorded_count,
                    )
                    awaiting_result_backfill = ended_result == "unknown"
                    print(
                        f"[MATCH] 对局结束（HUD 已消失），赛后复盘：{kills}/{deaths}/{assists} "
                        f"{hero_end}（结果：{ended_result}）；之后保持安静，等待下一局。"
                    )
                    adapter.reset()
                    queue.reset_cooldowns()
                    timers.clear()
                    gank_count = 0
                    boss_count = 0
                    deaths_after_warning = 0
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
                            if recent_one:
                                try:
                                    save_match_card(
                                        recent_one[0],
                                        persona_name=personas.current.name,
                                        trend_note=memory.build_player_context(),
                                    )
                                except OSError:
                                    pass
                            print(f"[MATCH] 已从结算界面回填本局胜负：{late_result}")
                # 选英雄阶段：禁用/选人发生变化时主动给一次英雄推荐（只从亮着头像的可选池里选）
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
                                    summary_snap,
                                    avail_snap,
                                    fallback_text=fallback_snap,
                                    knowledge_text=hints_snap,
                                )
                                print(f"[DRAFT] 选人建议：{out.text}")
                                tts.speak(out, voice_name=_select_voice(personas, tts), expected_gen=gen)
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
                    adapter.screen_state,
                    False,
                    fast_fps=fast_fps,
                    draft_fps=draft_fps,
                    idle_fps=idle_fps,
                )
                time.sleep(max(0.0, interval - (time.time() - t0)))
                continue

            if not in_match:
                in_match = True
                awaiting_result_backfill = False
                if fsm.phase == GamePhase.POST_GAME:
                    fsm.transition_to(GamePhase.IDLE_DESKTOP)
                if fsm.phase == GamePhase.IDLE_DESKTOP:
                    fsm.transition_to(GamePhase.PRE_GAME)
                fsm.transition_to(GamePhase.IN_GAME)
                print("[MATCH] 检测到进入对局，开始实时分析播报（已启用 ROI-only 快通道）。")

            all_events = list(events) + timers.poll_due(now=t0)
            for ev in all_events:
                if ev.event == "player_death" and (t0 - last_gank_ts) <= 20.0:
                    deaths_after_warning += 1
                if not control.should_speak(ev.priority, now=t0):
                    continue
                accepted, should_interrupt = queue.push(ev, now=t0)
                if accepted:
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
                    # P0 紧急预警：
                    # - hybrid 且携带具体敌方英雄名：主线程先秒播 0.14s 战术提示音，再异步动态播报保留英雄情报；
                    # - 否则：主线程立刻走零延迟模板 + 本地预录缓存秒播，绝不等待云端网络。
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
                            tts.speak(msg, voice_name=_select_voice(personas, tts), expected_gen=gen, skip_cache=True)

                        speech_worker.submit(_do_p0_dynamic)
                    else:
                        tts.speak(out, voice_name=_select_voice(personas, tts))
                        bridge.push_speech(out)
                    continue

                ev_snap = pending
                kda_snap = adapter.kda
                hero_snap = adapter.player_hero or "未知英雄"
                expected_gen = tts.current_generation()

                def _do_speak(
                    ev=ev_snap,
                    kda=kda_snap,
                    hero=hero_snap,
                    gen=expected_gen,
                ) -> None:
                    if not control.should_speak(ev.priority):
                        return
                    hints = kb.search("m3guo", ev.event.split("_")[0])
                    if ev.event in {"item_advice", "farm_item_ready"} and ev.data.get("advice_text"):
                        print(f"[ITEM] {ev.data.get('advice_text')}")
                    out = llm.phrase_event(ev, strategy_hint=hints[0] if hints else "")
                    if not control.should_speak(ev.priority) or gen != tts.current_generation():
                        return
                    control.set_last_spoken(out.text)
                    status = tts.speak(out, voice_name=_select_voice(personas, tts), expected_gen=gen)
                    if status == "stale":
                        return
                    if ev.data.get("highlight"):
                        kills, deaths, assists = kda
                        memory.record_highlight(
                            personas.current.id,
                            hero,
                            ev.event,
                            out.text,
                            f"{kills}/{deaths}/{assists}",
                        )
                        bridge.sync_highlight(ev.event, out.text)
                    else:
                        bridge.push_speech(out)

                speech_worker.submit(_do_speak)
            interval = adaptive_capture_interval(
                adapter.screen_state,
                True,
                fast_fps=fast_fps,
                draft_fps=draft_fps,
                idle_fps=idle_fps,
            )
            sleep_for = max(0.0, interval - (time.time() - t0))
            time.sleep(sleep_for)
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
                adapter=adapter,
                personas=personas,
                llm=llm,
                memory=memory,
                tts=tts,
                bridge=bridge,
                gank_count=gank_count,
                boss_count=boss_count,
                deaths_after_warning=deaths_after_warning,
                timers_used=timers.recorded_count,
            )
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
    ai_kb.release_cache()
    memory = MemoryStore(_memory_db_path(cfg))
    tts = _build_tts(cfg)
    bridge = _build_bridge(cfg)
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)

    control = CoachControlState()
    timers = DynamicTimerManager()
    print(f"\n=== 交互问答模式 | 游戏: 《梦三国 2》 | 当前人设: {personas.current.name} ({personas.current.id}) ===")
    print("提示：输入问题直接提问（如：炎魔怎么抢 / 出跳石还是红甲），支持「安静一分钟 / 只报危险 / 再说一遍 / 炎魔刚打完 / 我买了跳石 / 记住我喜欢打中路 / 叫我阿明 / 性能状态 / 回顾高光 / 切换教练」，输入 quit 退出。\n")

    try:
        while True:
            _drain_pet_events(
                pet,
                control=control,
                timers=timers,
                personas=personas,
                llm=llm,
                kb=kb,
                memory=memory,
                bridge=bridge,
                tts=tts,
            )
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
            _answer_user_text(
                user_text,
                control=control,
                timers=timers,
                personas=personas,
                llm=llm,
                kb=kb,
                memory=memory,
                bridge=bridge,
                tts=tts,
            )
    finally:
        if pet is not None:
            pet.stop()
        bridge.disconnect()
        memory.close()
        kb.close()
        print("已退出交互问答模式。")


def run_mic(persona_id: str | None = None) -> None:
    """Windows 麦克风免提语音对话与打断模式（与实时模式共享全套控制指令/动态记时/独立记忆）。"""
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

    control = CoachControlState()
    timers = DynamicTimerManager()
    bridge = _build_bridge(cfg)
    bridge.connect()
    pet = _build_local_pet(cfg, bridge)
    bridge.sync_persona(personas.current.id, personas.current.name, personas.current.voice)
    _sync_pet_status(bridge, control=control, timers=timers, screen_label="语音")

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
        _answer_user_text(
            text,
            control=control,
            timers=timers,
            personas=personas,
            llm=llm,
            kb=kb,
            memory=memory,
            bridge=bridge,
            tts=tts,
        )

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
    parser.add_argument("--live-api", action="store_true", help="demo 模式下也调用真实云端 LLM/TTS（默认离线零费用）")
    parser.add_argument("--doctor", action="store_true", help="执行环境与推广就绪体检（零费用、不连网）")
    args = parser.parse_args()

    if args.doctor:
        print(format_readiness_report(run_readiness_check()))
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
