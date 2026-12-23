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
