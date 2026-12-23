"""对局结束复盘生成器（含跨局趋势洞察与可分享战报卡片）。"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Sequence

from brain.memory_store import MatchRecord
from core.events import EventPriority, PersonaOutput

_RESULT_LABELS = {
    "win": "胜利",
    "loss": "失败",
    "draw": "平局",
    "unknown": "未识别",
}


def compute_player_diagnostics(matches: Sequence[MatchRecord]) -> dict[str, object]:
    """基于历史战绩提炼可量化的私教诊断指标（纯标准库，适合战报海报/看板展示）。"""
    rows = list(matches or [])
    if not rows:
        return {
            "games": 0,
            "avg_deaths": 0.0,
            "warn_death_rate": None,
            "evade_rate": None,
            "timer_usage_rate": 0.0,
            "top_hero": "",
            "top_hero_win_rate": None,
            "diagnosis": "先打 1~2 局，我会为你生成专属私教诊断。",
        }
    total_warn = sum(r.gank_warnings for r in rows)
    total_warn_deaths = sum(r.deaths_after_warning for r in rows)
    warn_death_rate = (total_warn_deaths / total_warn) if total_warn > 0 else None
    evade_rate = max(0.0, 1.0 - warn_death_rate) if warn_death_rate is not None else None
    avg_deaths = sum(r.deaths for r in rows) / len(rows)
    timer_games = sum(1 for r in rows if r.boss_timers_used > 0)
    timer_usage_rate = timer_games / len(rows)

    hero_counts: dict[str, list[int]] = {}
    for r in rows:
        if not r.hero or r.hero == "未知英雄":
            continue
        st = hero_counts.setdefault(r.hero, [0, 0, 0])
        st[0] += 1
        if r.result == "win":
            st[1] += 1
        elif r.result == "loss":
            st[2] += 1
    top_hero = ""
    top_hero_wr: float | None = None
    if hero_counts:
        top_hero, st = max(hero_counts.items(), key=lambda kv: kv[1][0])
        decided = st[1] + st[2]
        if decided > 0:
            top_hero_wr = st[1] / decided

    if warn_death_rate is not None and warn_death_rate >= 0.35 and total_warn >= 3:
        diagnosis = f"防抓预警后阵亡率 {warn_death_rate * 100:.0f}%（{total_warn_deaths}/{total_warn}）：听到提醒后建议立刻后撤两步，别再贪线。"
    elif avg_deaths >= 5.0:
        diagnosis = f"近 {len(rows)} 局场均阵亡 {avg_deaths:.1f} 次偏高：减少单带，优先跟团与补保命装。"
    elif evade_rate is not None and evade_rate >= 0.8 and total_warn >= 3:
        diagnosis = f"防抓躲避率高达 {evade_rate * 100:.0f}%（{total_warn - total_warn_deaths}/{total_warn}），继续保持！"
    elif timer_usage_rate < 0.2 and len(rows) >= 3:
        diagnosis = "近几局很少使用语音记时：打完炎魔/熊王随口说一句「炎魔刚打完」，控场会稳很多。"
    else:
        diagnosis = f"近 {len(rows)} 局整体节奏稳定（场均阵亡 {avg_deaths:.1f}），继续打磨团战入场时机。"

    return {
        "games": len(rows),
        "avg_deaths": round(avg_deaths, 2),
        "warn_death_rate": round(warn_death_rate, 3) if warn_death_rate is not None else None,
        "evade_rate": round(evade_rate, 3) if evade_rate is not None else None,
        "timer_usage_rate": round(timer_usage_rate, 3),
        "top_hero": top_hero,
        "top_hero_win_rate": round(top_hero_wr, 3) if top_hero_wr is not None else None,
        "diagnosis": diagnosis,
    }


def compute_trend_insights(
    *,
    hero: str,
    kills: int,
    deaths: int,
    assists: int,
    result: str,
    deaths_after_warning: int,
    recent_matches: Sequence[MatchRecord] | None = None,
) -> list[str]:
    """对比历史战绩提炼 1~2 条有温度的跨局趋势洞察。"""
    prev = list(recent_matches or [])
    if not prev:
        return []
    insights: list[str] = []
    avg_deaths = sum(r.deaths for r in prev) / len(prev)
    if avg_deaths >= 2.0 and deaths <= avg_deaths - 1.5:
        insights.append(f"阵亡比近 {len(prev)} 局均值少了 {avg_deaths - deaths:.1f} 次，生存意识明显进步")
    elif deaths >= avg_deaths + 2.5:
        insights.append(f"这把阵亡高于近 {len(prev)} 局均值（{avg_deaths:.1f} 次），下把注意节奏放缓")

    prev_warn_deaths = sum(r.deaths_after_warning for r in prev)
    if prev_warn_deaths >= 2 and deaths_after_warning == 0:
        insights.append("防抓预警执行到位，零次预警后阵亡")

    same_hero = [r for r in prev if r.hero and r.hero == hero]
    if same_hero:
        same_wins = sum(1 for r in same_hero if r.result == "win")
        same_losses = sum(1 for r in same_hero if r.result == "loss")
        if same_wins + same_losses >= 2:
            insights.append(f"近 {len(same_hero)} 局{hero}战绩 {same_wins}胜{same_losses}负")

    if result == "win":
        win_streak = 1
        for r in prev:
            if r.result == "win":
                win_streak += 1
            else:
                break
        if win_streak >= 2:
            insights.append(f"已达成 {win_streak} 连胜")
    elif result == "loss":
        lose_streak = 1
        for r in prev:
            if r.result == "loss":
                lose_streak += 1
            else:
                break
        if lose_streak >= 2:
            insights.append(f"最近 {lose_streak} 连败，先歇一口气调整心态")
    return insights[:2]


def build_post_game_summary(
    persona_id: str,
    hero: str,
    kills: int,
    deaths: int,
    assists: int,
    gank_warnings: int,
    boss_alerts: int,
    result: str = "unknown",
    *,
    deaths_after_warning: int = 0,
    key_items: list[str] | None = None,
    boss_timers_used: int = 0,
    recent_matches: Sequence[MatchRecord] | None = None,
) -> tuple[MatchRecord, PersonaOutput]:
    """根据本局统计、历史趋势与当前人设生成带具体改进点的赛后复盘文案和记忆记录。"""
    hero_name = hero or "未知英雄"
    kda = f"{kills}/{deaths}/{assists}"
    items_list = [str(x).strip() for x in (key_items or []) if str(x).strip()]
    items_txt = "、".join(items_list[:4])
    result_norm = str(result or "unknown").strip().lower()
    if result_norm not in _RESULT_LABELS:
        result_norm = "unknown"
    res_prefix = f"{_RESULT_LABELS[result_norm]}！" if result_norm in {"win", "loss"} else ""

    tips: list[str] = []
    if deaths_after_warning > 0:
        tips.append(f"有 {deaths_after_warning} 次是在防抓预警后仍被击杀，下局听到消失提醒建议更早退两步")
    elif gank_warnings > 0:
        tips.append("防抓预警执行不错，基本都避开了被抓")
    if deaths >= 5 and deaths > kills + 2:
        tips.append("阵亡偏多，前期少单带、多跟团补出保命装")
    elif kills + assists >= 10 and deaths <= 2:
        tips.append("节奏与存活控制很稳，继续保持")
    if items_txt:
        tips.append(f"本局记录关键装：{items_txt}")
    if boss_timers_used > 0:
        tips.append(f"主动记时资源 {boss_timers_used} 次，控场意识很好")
    trends = compute_trend_insights(
        hero=hero_name,
        kills=kills,
        deaths=deaths,
        assists=assists,
        result=result_norm,
        deaths_after_warning=deaths_after_warning,
        recent_matches=recent_matches,
    )
    tips.extend(trends)
    tip_tail = ("；" + "；".join(tips) + "。") if tips else ""

    if persona_id == "coach":
        text = f"{res_prefix}本局 {hero_name} 战绩 {kda}，防抓预警 {gank_warnings} 次、BOSS 提醒 {boss_alerts} 次{tip_tail or '。下局继续保持视野与节奏。'}"
        emotion = "calm"
    elif persona_id == "companion":
        text = f"{res_prefix}这局 {hero_name} 打出 {kda} 啦！防抓提醒了 {gank_warnings} 次、BOSS 提醒 {boss_alerts} 次{tip_tail or '，辛苦啦休息一下吧~'}"
        emotion = "comfort" if (result_norm == "loss" or deaths > kills) else "hyped"
    else:
        text = f"{res_prefix}打完啦兄弟！这把 {hero_name} {kda}，防抓喊了你 {gank_warnings} 次、BOSS 提醒 {boss_alerts} 次{tip_tail or '，下把继续干！'}"
        emotion = "comfort" if result_norm == "loss" else "playful"

    record = MatchRecord(
        hero=hero_name,
        kills=kills,
        deaths=deaths,
        assists=assists,
        result=result_norm,
        gank_warnings=gank_warnings,
        summary=text,
        boss_alerts=boss_alerts,
        deaths_after_warning=deaths_after_warning,
        key_items=items_txt,
        boss_timers_used=boss_timers_used,
    )
    output = PersonaOutput(
        text=text,
        emotion=emotion,
        intensity=0.65,
        priority=EventPriority.P3_EMOTION,
        source_event="post_game_summary",
    )
    return record, output


def render_match_card_html(
    record: MatchRecord,
    *,
    persona_name: str = "开黑老哥",
    trend_note: str = "",
) -> str:
    """生成纯静态、零外部依赖的可分享赛后复盘卡片 HTML。"""
    res_label = _RESULT_LABELS.get(record.result, "未识别")
    accent = {"win": "#22c55e", "loss": "#ef4444", "draw": "#f59e0b"}.get(record.result, "#3b82f6")
    hero = html.escape(record.hero or "未知英雄")
    summary = html.escape(record.summary or "")
    items = html.escape(record.key_items or "未记录")
    persona = html.escape(persona_name or "AI 陪玩")
    trend_html = f'<div class="trend">{html.escape(trend_note)}</div>' if trend_note else ""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Game Coach 战报 - {hero}</title>
<style>
  body {{ margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
         background:#0b1120; color:#e2e8f0; font-family:"Microsoft YaHei UI",system-ui,sans-serif; }}
  .card {{ width:420px; padding:24px; border-radius:20px; background:linear-gradient(145deg,#111827,#1e293b);
          border:1px solid rgba(148,163,184,.2); box-shadow:0 20px 50px rgba(0,0,0,.45); }}
  .top {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; }}
  .badge {{ padding:4px 12px; border-radius:999px; font-weight:700; font-size:13px; color:#fff; background:{accent}; }}
  .sub {{ font-size:12px; color:#94a3b8; }}
  .hero {{ font-size:26px; font-weight:800; letter-spacing:.5px; }}
  .kda {{ font-size:32px; font-weight:800; color:#f8fafc; margin:6px 0 16px; }}
  .grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-bottom:14px; }}
  .stat {{ background:rgba(15,23,42,.7); padding:10px; border-radius:12px; text-align:center; }}
  .stat b {{ display:block; font-size:18px; color:#f8fafc; }}
  .stat span {{ font-size:11px; color:#94a3b8; }}
  .items {{ font-size:12px; color:#cbd5e1; margin-bottom:12px; }}
  .trend {{ font-size:12px; color:#fbbf24; margin-bottom:10px; }}
  .summary {{ padding:12px 14px; border-radius:12px; background:rgba(59,130,246,.12);
             border-left:3px solid {accent}; font-size:13px; line-height:1.6; }}
  .foot {{ margin-top:14px; font-size:11px; color:#64748b; text-align:right; }}
</style>
</head>
<body>
  <div class="card">
    <div class="top"><span class="sub">《梦三国 2》赛后复盘</span><span class="badge">{res_label}</span></div>
    <div class="hero">{hero}</div>
    <div class="kda">{record.kills} / {record.deaths} / {record.assists}</div>
    <div class="grid">
      <div class="stat"><b>{record.gank_warnings}</b><span>防抓预警</span></div>
      <div class="stat"><b>{record.deaths_after_warning}</b><span>预警后阵亡</span></div>
      <div class="stat"><b>{record.boss_alerts}</b><span>BOSS 提醒</span></div>
    </div>
    <div class="items">关键装备：{items}</div>
    {trend_html}
    <div class="summary">{summary}</div>
    <div class="foot">由 {persona} · Game Coach AI 生成</div>
  </div>
</body>
</html>
"""


def save_match_card(
    record: MatchRecord,
    out_path: str | Path = "data/recaps/latest_recap.html",
    *,
    persona_name: str = "开黑老哥",
    trend_note: str = "",
) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_match_card_html(record, persona_name=persona_name, trend_note=trend_note),
        encoding="utf-8",
    )
    return path


def build_lifecycle_line(
    stage: str,
    *,
    persona_id: str = "bro",
    recent_matches: Sequence[MatchRecord] | None = None,
    win_streak: int = 0,
    lose_streak: int = 0,
    persona_notes: dict[str, str] | None = None,
) -> PersonaOutput | None:
    """生成开局问候（match_start）与回大厅收尾（lobby_return）情绪衔接话术（贯通玩家称呼与小目标）。"""
    prev = list(recent_matches or [])
    last = prev[0] if prev else None
    notes = persona_notes or {}
    nick = str(notes.get("称呼") or "").strip()
    call_name = nick or ("兄弟" if persona_id == "bro" else "")
    goal = str(notes.get("next_goal") or "").strip()
    if stage == "match_start":
        if win_streak >= 2:
            texts = {
                "coach": f"当前 {win_streak} 连胜，保持节奏与视野纪律。",
                "companion": f"{call_name}已经 {win_streak} 连胜啦！这把继续稳稳拿下哦~",
                "bro": f"{call_name} {win_streak} 连胜了，这把趁热继续冲！".strip(),
            }
            emotion = "hyped"
        elif lose_streak >= 2:
            texts = {
                "coach": "上几局节奏受损，这把先稳对线、控阵亡、跟团发育。",
                "companion": f"{call_name}前两把没关系呀，这把咱慢慢来，我帮你盯紧小地图~",
                "bro": f"前两把翻篇了{call_name}，这把稳住发育，肯定能赢回来！",
            }
            emotion = "comfort"
        elif last and last.result == "loss":
            texts = {
                "coach": f"上局 {last.hero} 失利，本局开局先稳兵线和河道视野。",
                "companion": "新的一局开始啦，忘记上一把，这次加油哦~",
                "bro": f"新局开打！上把翻篇，{call_name}这把咱好好干回来！",
            }
            emotion = "calm"
        else:
            texts = {
                "coach": "对局开始，已进入实时监测，专注补线与视野。",
                "companion": f"{call_name}开局啦！我会一直陪着你盯小地图哦~",
                "bro": f"开打啦{call_name}！小地图交给我盯着，放心操作！",
            }
            emotion = "calm"
        text = texts.get(persona_id, texts["bro"])
        if goal:
            text += f" 小目标：{goal}。"
        return PersonaOutput(
            text=text,
            emotion=emotion,
            intensity=0.6,
            priority=EventPriority.P2_ADVICE,
            source_event="lifecycle_opening",
        )
    if stage == "lobby_return":
        texts = {
            "coach": "已回到大厅，复盘卡片已生成，需要休息或继续随时叫我。",
            "companion": "回到大厅啦，歇一口气喝点水，下一局我还在哦~",
            "bro": "回大厅了兄弟，想看上把战报叫我一声，随时继续开黑！",
        }
        return PersonaOutput(
            text=texts.get(persona_id, texts["bro"]),
            emotion="calm",
            intensity=0.5,
            priority=EventPriority.P3_EMOTION,
            source_event="lifecycle_lobby",
        )
    return None


def _svg_polyline(values: list[float], width: int = 360, height: int = 90, color: str = "#38bdf8") -> str:
    if not values:
        return '<div class="empty">暂无曲线数据</div>'
    if len(values) == 1:
        y = height // 2
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart">'
            f'<circle cx="{width // 2}" cy="{y}" r="4" fill="{color}"/></svg>'
        )
    lo, hi = min(values), max(values)
    span = max(1e-6, hi - lo)
    pad = 10.0
    pts: list[str] = []
    for i, v in enumerate(values):
        x = pad + (width - 2 * pad) * (i / (len(values) - 1))
        y = height - pad - (height - 2 * pad) * ((v - lo) / span)
        pts.append(f"{x:.1f},{y:.1f}")
    circles = "".join(
        f'<circle cx="{p.split(",")[0]}" cy="{p.split(",")[1]}" r="3" fill="{color}"/>'
        for p in pts
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>'
        f"{circles}</svg>"
    )


def render_dashboard_html(
    matches: Sequence[MatchRecord],
    *,
    persona_name: str = "开黑老哥",
    affinity: dict[str, int] | None = None,
    highlights: Sequence[object] | None = None,
) -> str:
    """生成零外部依赖的多局趋势看板 HTML（含内联 SVG 阵亡曲线与防抓执行率）。"""
    rows = list(matches)  # 最新在前
    chron = list(reversed(rows))
    wins = sum(1 for r in rows if r.result == "win")
    losses = sum(1 for r in rows if r.result == "loss")
    decided = wins + losses
    win_rate = f"{wins / decided * 100:.0f}%" if decided > 0 else "--"
    total_warn = sum(r.gank_warnings for r in rows)
    total_warn_deaths = sum(r.deaths_after_warning for r in rows)
    evade_rate = f"{max(0.0, (1.0 - total_warn_deaths / total_warn)) * 100:.0f}%" if total_warn > 0 else "--"
    avg_deaths = f"{sum(r.deaths for r in rows) / len(rows):.1f}" if rows else "--"
    death_svg = _svg_polyline([float(r.deaths) for r in chron], color="#f97316")

    # 英雄统计
    hero_stats: dict[str, list[int]] = {}
    for r in rows:
        name = r.hero or "未知英雄"
        st = hero_stats.setdefault(name, [0, 0, 0])  # total, win, loss
        st[0] += 1
        if r.result == "win":
            st[1] += 1
        elif r.result == "loss":
            st[2] += 1
    hero_rows_html = "".join(
        f"<tr><td>{html.escape(h)}</td><td>{st[0]}</td><td>{st[1]}胜/{st[2]}负</td></tr>"
        for h, st in sorted(hero_stats.items(), key=lambda kv: -kv[1][0])[:6]
    ) or '<tr><td colspan="3" class="empty">暂无对局</td></tr>'

    match_rows_html = "".join(
        f'<tr><td><span class="tag tag-{html.escape(r.result)}">{_RESULT_LABELS.get(r.result, "未知")}</span></td>'
        f"<td>{html.escape(r.hero)}</td><td>{r.kills}/{r.deaths}/{r.assists}</td>"
        f"<td>{r.gank_warnings} / {r.deaths_after_warning}</td></tr>"
        for r in rows[:12]
    ) or '<tr><td colspan="4" class="empty">暂无历史对局</td></tr>'

    hl_html = "".join(
        f'<li><b>{html.escape(str(getattr(m, "hero", "")))}</b> · {html.escape(str(getattr(m, "text", "")))}</li>'
        for m in list(highlights or [])[:6]
    ) or '<li class="empty">还没有记录高光时刻</li>'

    aff = affinity or {}
    aff_txt = f"共同对局 {aff.get('matches', 0)} · 对话 {aff.get('chats', 0)} · 高光 {aff.get('highlights', 0)}"
    diag = compute_player_diagnostics(rows)
    diag_txt = html.escape(str(diag.get("diagnosis") or ""))
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Game Coach 趋势看板</title>
<style>
  body {{ margin:0; padding:28px 16px; background:#0b1120; color:#e2e8f0;
         font-family:"Microsoft YaHei UI",system-ui,sans-serif; }}
  .wrap {{ max-width:860px; margin:0 auto; }}
  h1 {{ font-size:22px; margin:0 0 6px; }}
  .sub {{ font-size:12px; color:#94a3b8; margin-bottom:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#111827; border:1px solid rgba(148,163,184,.18); border-radius:14px; padding:14px; }}
  .kpi b {{ display:block; font-size:26px; color:#f8fafc; }}
  .kpi span {{ font-size:12px; color:#94a3b8; }}
  .diag {{ background:rgba(56,189,248,.1); border:1px solid rgba(56,189,248,.28); border-left:4px solid #38bdf8;
           border-radius:12px; padding:12px 14px; margin-bottom:16px; font-size:13px; line-height:1.6; }}
  .panel {{ background:#111827; border:1px solid rgba(148,163,184,.18); border-radius:14px; padding:16px; margin-bottom:16px; }}
  .panel h2 {{ font-size:14px; margin:0 0 12px; color:#cbd5e1; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  .chart {{ width:100%; height:96px; background:#0f172a; border-radius:10px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:7px 6px; border-bottom:1px solid rgba(148,163,184,.12); }}
  th {{ color:#94a3b8; font-weight:600; }}
  .tag {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; color:#fff; }}
  .tag-win {{ background:#16a34a; }} .tag-loss {{ background:#dc2626; }} .tag-draw {{ background:#d97706; }} .tag-unknown {{ background:#475569; }}
  ul {{ margin:0; padding-left:18px; font-size:13px; line-height:1.7; }}
  .empty {{ color:#64748b; font-size:12px; }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>《梦三国 2》趋势看板</h1>
    <div class="sub">当前伙伴：{html.escape(persona_name)} · {html.escape(aff_txt)}</div>
    <div class="kpis">
      <div class="kpi"><b>{len(rows)}</b><span>记录对局</span></div>
      <div class="kpi"><b>{win_rate}</b><span>胜率（{wins}胜/{losses}负）</span></div>
      <div class="kpi"><b>{evade_rate}</b><span>防抓躲避率</span></div>
      <div class="kpi"><b>{avg_deaths}</b><span>场均阵亡</span></div>
    </div>
    <div class="diag"><b>私教诊断：</b>{diag_txt}</div>
    <div class="panel"><h2>近期阵亡走势（从早到近）</h2>{death_svg}</div>
    <div class="grid2">
      <div class="panel"><h2>常用英雄</h2><table><tr><th>英雄</th><th>局数</th><th>胜负</th></tr>{hero_rows_html}</table></div>
      <div class="panel"><h2>高光时刻</h2><ul>{hl_html}</ul></div>
    </div>
    <div class="panel"><h2>最近对局明细</h2><table><tr><th>结果</th><th>英雄</th><th>K/D/A</th><th>预警/后死</th></tr>{match_rows_html}</table></div>
  </div>
</body>
</html>
"""


def save_dashboard(
    matches: Sequence[MatchRecord],
    out_path: str | Path = "data/recaps/dashboard.html",
    *,
    persona_name: str = "开黑老哥",
    affinity: dict[str, int] | None = None,
    highlights: Sequence[object] | None = None,
) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_dashboard_html(matches, persona_name=persona_name, affinity=affinity, highlights=highlights),
        encoding="utf-8",
    )
    return path
