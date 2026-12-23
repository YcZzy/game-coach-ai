"""对话后轻量玩家画像提取器（纯标准库，零额外依赖）。

从玩家日常对话/提问中抽取称呼、常玩英雄/位置、近期心态，写入 `persona_notes`，
让开局问候、事件提醒、选人建议和赛后复盘都能持续记住你是谁。
"""

from __future__ import annotations

import re

_NICK_RE = re.compile(r"(?:以后)?叫我([^\s，,。！!？?]{1,8})")
_MAIN_HERO_RE = re.compile(r"(?:我)?(?:平时|常玩|主玩|喜欢玩|拿手|本命)(?:的是)?([\u4e00-\u9fff\*＊]{2,6})")
_ROLE_WORDS = {
    "打野": "打野",
    "中路": "中路",
    "中单": "中路",
    "辅助": "辅助",
    "优势路": "优势路",
    "劣势路": "劣势路",
    "射手": "优势路",
    "前排": "劣势路",
}


def extract_player_notes(text: str) -> dict[str, str]:
    """返回可持久化的轻量画像键值（为空表示未提取到新信息）。"""
    s = str(text or "").strip()
    if not s:
        return {}
    notes: dict[str, str] = {}

    m_nick = _NICK_RE.search(s)
    if m_nick:
        nick = m_nick.group(1).strip()
        if nick and not any(bad in nick for bad in ("什么", "咋", "怎么")):
            notes["称呼"] = nick

    m_hero = _MAIN_HERO_RE.search(s)
    if m_hero:
        cand = m_hero.group(1).replace("＊", "*").strip()
        if cand and not any(bad in cand for bad in ("什么", "哪个", "英雄", "一下", "游戏")):
            notes["主玩英雄"] = cand

    for kw, role in _ROLE_WORDS.items():
        if any(p in s for p in (f"我玩{kw}", f"主玩{kw}", f"擅长{kw}", f"常打{kw}", f"我打{kw}")):
            notes["偏好位置"] = role
            break

    if any(w in s for w in ("连败", "心态崩", "好难受", "输惨", "上头了")):
        notes["近期心态"] = "易烦躁需多鼓励"
    elif any(w in s for w in ("连胜", "手感好", "状态火热")):
        notes["近期心态"] = "手感火热"
    return notes
