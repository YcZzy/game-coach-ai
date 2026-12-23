"""TTS 发音文本规范化工具（纯标准库，零依赖）。

目的：
- 仅在送给 TTS 合成之前清理游戏内部符号，桌宠气泡与战报卡片仍保留规范原名；
- 将 `禁魔*噬魂古杖.3` -> `三级禁魔噬魂古杖`，`瞬移*疾电靴` -> `瞬移疾电靴`，
  避免 TTS 念出“星号”、“点三”等出戏发音。
"""

from __future__ import annotations

import re

_TIER_MAP = {
    "1": "一级",
    "2": "二级",
    "3": "三级",
    "4": "四级",
    "5": "五级",
}

# 匹配 `装备名.2` / `装备名.3`（注意不要误伤小数如 3.5 秒、0.5s；后缀放后方避免贪婪误吃动词前缀）
_TIER_SUFFIX_RE = re.compile(r"([\u4e00-\u9fff\*＊])\.([1-5])(?![0-9])")
# 去掉 Markdown 标记与多余符号
_MARKDOWN_RE = re.compile(r"[`#*_]{2,}|[`]")
_TILDE_RE = re.compile(r"[~～]{2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def sanitize_for_tts(text: str) -> str:
    """将文本清洗为适合中文语音合成的自然朗读文本。"""
    s = str(text or "").strip()
    if not s:
        return ""
    s = s.replace("＊", "*")

    # 1. 高阶升级装备后缀：禁魔*噬魂古杖.3 -> 禁魔噬魂古杖三级
    def _replace_tier(m: re.Match[str]) -> str:
        ch = m.group(1).replace("*", "")
        tier = _TIER_MAP.get(m.group(2), "")
        return f"{ch}{tier}"

    s = _TIER_SUFFIX_RE.sub(_replace_tier, s)

    # 2. 英雄/装备名里的星号连接符（如 梦*关羽 / 瞬移*疾电靴）去除，避免读成“星”
    s = re.sub(r"([\u4e00-\u9fffA-Za-z])\*([\u4e00-\u9fffA-Za-z])", r"\1\2", s)

    # 3. 常见英文缩写/斜杠转自然读法
    s = s.replace("KDA", "战绩")
    s = _MARKDOWN_RE.sub("", s)
    s = _TILDE_RE.sub("~", s)
    s = _MULTI_SPACE_RE.sub(" ", s)
    return s.strip()
