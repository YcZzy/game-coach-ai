"""对局结束复盘生成器。"""

from __future__ import annotations

from brain.memory_store import MatchRecord
from core.events import EventPriority, PersonaOutput


def build_post_game_summary(
    persona_id: str,
    hero: str,
    kills: int,
    deaths: int,
    assists: int,
    gank_warnings: int,
    boss_alerts: int,
    result: str = "unknown",
) -> tuple[MatchRecord, PersonaOutput]:
    """根据本局统计与当前人设生成简洁的赛后复盘文案和记忆记录。"""
    hero_name = hero or "未知英雄"
    kda = f"{kills}/{deaths}/{assists}"

    if persona_id == "coach":
        text = f"本局 {hero_name} 战绩 {kda}，触发防抓预警 {gank_warnings} 次、BOSS 提醒 {boss_alerts} 次。下局继续保持视野与节奏。"
        emotion = "calm"
    elif persona_id == "companion":
        text = f"这局 {hero_name} 打出 {kda} 啦！我帮你防抓提醒了 {gank_warnings} 次、BOSS 提醒 {boss_alerts} 次，辛苦啦休息一下吧~"
        emotion = "comfort" if deaths > kills else "hyped"
    else:
        text = f"打完啦兄弟！这把 {hero_name} {kda}，防抓喊了你 {gank_warnings} 次、BOSS 提醒 {boss_alerts} 次，下把继续干！"
        emotion = "playful"

    record = MatchRecord(
        hero=hero_name,
        kills=kills,
        deaths=deaths,
        assists=assists,
        result=result,
        gank_warnings=gank_warnings,
        summary=text,
    )
    output = PersonaOutput(
        text=text,
        emotion=emotion,
        intensity=0.65,
        priority=EventPriority.P3_EMOTION,
        source_event="post_game_summary",
    )
    return record, output
