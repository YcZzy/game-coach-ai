"""统一指令路由、上下文拼装与问答调度（从 main.py 解耦）。"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from core.events import EventPriority, PersonaOutput
from core.perf import PerfMonitor, get_process_memory_mb
from core.voice_commands import parse_voice_command


@dataclass
class CommandContext:
    """集中承载 chat / mic / live / pet 共用的会话组件。"""

    control: Any
    timers: Any
    personas: Any
    llm: Any
    kb: Any
    memory: Any
    bridge: Any
    tts: Any
    adapter: Any | None = None
    perf: PerfMonitor | None = None
    decision_log: Any | None = None


# 英文事件名 -> 中文攻略库检索词映射（修复此前用 ev.event.split("_")[0] 查中文库 0 命中的问题）
EVENT_QUERY_MAP: dict[str, str] = {
    "boss_upcoming": "BOSS 炎魔",
    "push_tower_window": "推塔 推进",
    "lane_opening_tip": "对线 抢2",
    "roam_window_tip": "游走 支援",
    "farm_item_ready": "刷钱 出装",
    "item_advice": "出装",
    "player_kill": "节奏 滚雪球",
    "multi_kill_hype": "推塔 炎魔",
    "killing_spree": "节奏 防抓",
    "low_hp_escape": "保命 撤退",
    "comeback_moment": "逆风 翻盘",
    "player_death": "视野 防抓",
}


def event_kb_query(event_name: str, player_hero: str = "") -> str:
    """将英文事件名映射为中文攻略库检索词（可附带玩家英雄名）。"""
    base = EVENT_QUERY_MAP.get(str(event_name or ""), "")
    hero = str(player_hero or "").strip()
    if hero and hero != "未知英雄" and event_name in {"lane_opening_tip", "roam_window_tip", "item_advice", "farm_item_ready"}:
        return f"{hero} {base}".strip()
    return base or str(event_name or "").split("_")[0]


def verbosity_label(prio: EventPriority) -> str:
    if prio == EventPriority.P0_EMERGENCY:
        return "danger_only"
    if prio == EventPriority.P1_OBJECTIVE:
        return "concise"
    return "full"


def p0_has_specific_entity(ev: object) -> bool:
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


def sync_pet_status(ctx: CommandContext, *, screen_label: str = "待机") -> None:
    timer_text = ctx.timers.summary().replace("动态计时：", "").split("、", 1)[0]
    ram_mb = get_process_memory_mb() if ctx.perf is None else ctx.perf.snapshot()["ram_mb"]
    ctx.bridge.sync_status(
        screen_label=screen_label,
        muted=ctx.control.is_muted() or ctx.control.is_quiet(),
        verbosity=verbosity_label(ctx.control.max_priority),
        timer_text=timer_text,
        ram_mb=ram_mb,
    )


def live_state_summary(adapter: Any, suffix: str = "") -> str:
    """给语音问答提供当前界面 + 实时对局状态，让回答能结合实际状态。"""
    from adapters.m3guo.screen_state import ScreenState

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


def _qa_grounding_ok(state_summary: str, reply: str) -> bool:
    """轻量问答护栏：未连接对局画面时严禁编造“现在在选英雄界面/现在是12分30秒”。"""
    txt = str(reply or "")
    st = str(state_summary or "")
    if "未连接实时对局画面" in st:
        if any(bad in txt for bad in ("现在在选英雄", "现在是12分", "现在是17分", "刚刚检测到")):
            return False
    return True


def _speak_and_push(ctx: CommandContext, out: PersonaOutput) -> None:
    ctx.control.set_last_spoken(out.text)
    ctx.tts.speak(out, voice_name=ctx.personas.current.voice)
    ctx.bridge.push_speech(out)


def handle_control_or_timer(text: str, ctx: CommandContext) -> bool:
    """处理免手控制指令与动态记时；已处理返回 True，普通问答返回 False。"""
    cmd = parse_voice_command(text)
    if cmd is not None:
        if ctx.decision_log is not None:
            ctx.decision_log.log(f"cmd:{cmd.kind}", accepted=True, reason="voice_command", meta={"value": cmd.value})
        if cmd.kind == "switch_persona":
            prof = ctx.personas.switch(cmd.value)
            if ctx.llm is not None:
                ctx.llm.clear_history()
            ctx.bridge.sync_persona(prof.id, prof.name, prof.voice)
            print(f"[PERSONA] 已切换为：{prof.name} ({prof.id})")
            out = PersonaOutput(
                text=f"你好呀，现在是{prof.name}陪你开黑！",
                emotion="playful" if prof.id == "companion" else "calm",
                intensity=0.6,
                priority=EventPriority.P2_ADVICE,
                source_event="switch_persona",
            )
            _speak_and_push(ctx, out)
            return True
        if cmd.kind == "quiet":
            ctx.control.quiet_for(cmd.seconds)
            print(f"[CTRL] 好的，接下来 {int(cmd.seconds)} 秒保持安静，但致命危险我仍会提醒你。")
            sync_pet_status(ctx)
            return True
        if cmd.kind == "mute":
            ctx.control.mute_for(cmd.seconds)
            print(f"[CTRL] 好的，安静 {int(cmd.seconds)} 秒，需要时叫我恢复播报。")
            sync_pet_status(ctx)
            return True
        if cmd.kind == "unmute":
            ctx.control.unmute()
            out = PersonaOutput(text="收到，恢复播报啦！", emotion="calm", intensity=0.5, priority=EventPriority.P2_ADVICE, source_event="control")
            ctx.tts.speak(out, voice_name=ctx.personas.current.voice)
            ctx.bridge.push_speech(out)
            sync_pet_status(ctx)
            return True
        if cmd.kind == "verbosity" and cmd.max_priority is not None:
            ctx.control.set_max_priority(cmd.max_priority)
            labels = {"danger_only": "只报危险", "concise": "精简播报", "full": "全部播报"}
            out = PersonaOutput(
                text=f"好的，已切换为{labels.get(cmd.value, '正常')}模式。",
                emotion="calm",
                intensity=0.5,
                priority=EventPriority.P2_ADVICE,
                source_event="control",
            )
            ctx.tts.speak(out, voice_name=ctx.personas.current.voice)
            ctx.bridge.push_speech(out)
            sync_pet_status(ctx)
            return True
        if cmd.kind == "replay":
            last = ctx.control.last_spoken
            if last:
                out = PersonaOutput(text=f"刚说的是：{last}", emotion="calm", intensity=0.6, priority=EventPriority.P2_ADVICE, source_event="replay")
                ctx.tts.speak(out, voice_name=ctx.personas.current.voice)
                ctx.bridge.push_speech(out)
            else:
                print("[CTRL] 还没有可重播的上一句话。")
            return True
        if cmd.kind == "status":
            brief = ctx.perf.format_brief() if ctx.perf is not None else f"内存约 {get_process_memory_mb():.0f}MB"
            timer_ctx = ctx.timers.summary()
            msg = f"当前运行轻快，{brief}" + (f"；{timer_ctx}" if timer_ctx else "")
            print(f"[PERF] {msg}")
            out = PersonaOutput(text=msg, emotion="calm", intensity=0.45, priority=EventPriority.P2_ADVICE, source_event="status")
            _speak_and_push(ctx, out)
            return True
        if cmd.kind == "highlights":
            moments = ctx.memory.recent_highlights(limit=3, persona_id=ctx.personas.current.id) if ctx.memory is not None else []
            if moments:
                msg = "最近高光：" + "；".join(f"{m.hero}·{m.text}" for m in moments)
                emotion = "highlight"
            else:
                msg = "暂时还没记到高光时刻，这把打个多杀我帮你存起来！"
                emotion = "calm"
            out = PersonaOutput(text=msg, emotion=emotion, intensity=0.65, priority=EventPriority.P3_EMOTION, source_event="highlights")
            _speak_and_push(ctx, out)
            return True
        if cmd.kind == "recap":
            recent = ctx.memory.recent_matches(limit=1) if ctx.memory is not None else []
            if recent:
                msg = recent[0].summary
            else:
                msg = "还没有记录到对局复盘，打完一局我会自动帮你生成战报卡片！"
            out = PersonaOutput(text=msg, emotion="calm", intensity=0.6, priority=EventPriority.P2_ADVICE, source_event="recap")
            _speak_and_push(ctx, out)
            return True
        if cmd.kind == "set_preference":
            if ctx.memory is not None:
                ctx.memory.set_persona_note(ctx.personas.current.id, cmd.note_key or "偏好", cmd.value)
            out = PersonaOutput(
                text=f"记好啦，{cmd.note_key or '偏好'}是{cmd.value}，我会一直记着！",
                emotion="comfort" if ctx.personas.current.id == "companion" else "calm",
                intensity=0.55,
                priority=EventPriority.P2_ADVICE,
                source_event="memory_note",
            )
            _speak_and_push(ctx, out)
            return True
        if cmd.kind == "pet_toggle":
            collapsed = cmd.value == "collapse"
            ctx.bridge.sync_pet_visibility(collapsed)
            print(f"[PET] {'已收起桌宠' if collapsed else '已展开桌宠'}。")
            return True
        if cmd.kind == "item_owned":
            item_name = ctx.adapter.mark_item_owned(cmd.value) if ctx.adapter is not None else cmd.value
            out = PersonaOutput(
                text=f"记下了，已买{item_name}，后面帮你看下一件！",
                emotion="calm",
                intensity=0.5,
                priority=EventPriority.P2_ADVICE,
                source_event="item_owned",
            )
            _speak_and_push(ctx, out)
            return True

    timer = ctx.timers.try_record_from_text(text)
    if timer is not None:
        remain = max(1, int(round(timer.due_at - time.time())))
        out = PersonaOutput(
            text=f"记下了！{timer.label}大约 {remain} 秒后刷新，快到点我提醒你。",
            emotion="calm",
            intensity=0.6,
            priority=EventPriority.P2_ADVICE,
            source_event="dynamic_timer",
        )
        _speak_and_push(ctx, out)
        sync_pet_status(ctx)
        return True
    return False


def _boss_schedule_hint() -> str:
    try:
        from adapters.m3guo.rules import load_boss_schedule

        sched = load_boss_schedule("entertainment")
        parts: list[str] = []
        for b in sched.get("bosses") or []:
            mm, ss = divmod(int(b.get("spawn_sec") or 0), 60)
            parts.append(f"{b.get('name')}约{mm:02d}:{ss:02d}首刷（重生{int(b.get('respawn_sec') or 300) // 60}分钟）")
        po = sched.get("periodic_objectives") or {}
        if po.get("rune_interval_sec"):
            parts.append(f"河道精元每{int(po['rune_interval_sec']) // 60}分钟刷新")
        parts.append("精确数值以局内F9为准")
        return "；".join(parts)
    except Exception:
        return ""


def answer_user_text(
    text: str,
    ctx: CommandContext,
    *,
    fallback_state: str = "未连接实时对局画面（纯问答模式，不要猜测当前界面或编造对局时间）",
) -> None:
    """统一处理玩家文字/语音/桌宠提问或指令（含意图路由 + 黑匣子死因复盘 + 时间表直查）。"""
    if handle_control_or_timer(text, ctx):
        return
    from brain.intent_router import classify_user_intent

    t0 = time.perf_counter()
    ctx.bridge.sync_mic_state("thinking")
    intent = classify_user_intent(text)
    hints: list[str] = []
    if intent.use_death_autopsy:
        autopsy = getattr(getattr(ctx.adapter, "timeline", None), "last_death", None) if ctx.adapter is not None else None
        if autopsy is not None:
            hints.append(autopsy.summary)
        else:
            hints.append("暂无上一波阵亡的黑匣子记录（需进入实时对局监测后自动记录）。")
    if intent.use_boss_schedule:
        sched_hint = _boss_schedule_hint()
        if sched_hint:
            hints.append(sched_hint)
    if intent.use_rag:
        hints.extend(ctx.kb.search_query("m3guo", text, limit=2))
    timer_ctx = ctx.timers.summary()
    persona_ctx = ctx.memory.build_persona_context(ctx.personas.current.id)
    extra_ctx = "；".join(x for x in (persona_ctx, timer_ctx) if x)
    state_summary = (
        live_state_summary(ctx.adapter, extra_ctx)
        if ctx.adapter is not None
        else "；".join(x for x in (fallback_state, extra_ctx) if x)
    )
    out = ctx.llm.answer_question(text, strategy_hints=hints, state_summary=state_summary)
    if not _qa_grounding_ok(state_summary, out.text) and hints:
        out.text = hints[0]
        out.used_llm = False
    ctx.memory.record_interaction(ctx.personas.current.id, kind="chat")
    try:
        from brain.profile_extractor import extract_player_notes

        for k, v in extract_player_notes(text).items():
            ctx.memory.set_persona_note(ctx.personas.current.id, k, v)
    except Exception:
        pass
    if ctx.decision_log is not None:
        ctx.decision_log.log(
            f"user_question:{intent.intent}",
            priority=int(out.priority),
            accepted=True,
            reason="llm_ok" if out.used_llm else "rag_fallback",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    _speak_and_push(ctx, out)
    ctx.bridge.sync_mic_state("idle")
