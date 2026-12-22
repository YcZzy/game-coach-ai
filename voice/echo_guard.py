"""语音回声/口头禅过滤：过滤麦克风误录到的 AI 自身播报与无意义语气词。

配合 WindowsMicListener 的 mute_check 形成双保险：
1. 采集阶段：AI 播报期间直接静音麦克风；
2. 转写阶段：若仍有残留回声（如"嗯。"）或口头禅被识别成文字，直接丢弃，不送 LLM、不回复。
"""

from __future__ import annotations

from collections import Counter
import re

_FILLERS = {
    "嗯",
    "嗯嗯",
    "恩",
    "恩恩",
    "啊",
    "阿",
    "哦",
    "噢",
    "喔",
    "呃",
    "额",
    "唉",
    "哎",
    "诶",
    "喂",
    "哈",
    "嘿",
    "好的",
    "好",
    "行",
    "对",
    "是",
    "ok",
    "okay",
}

_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)

# 拟声/感叹类语气词：ASR 常把笑声、咳嗽、环境音听成这些字（如 "咳咳咳。"、"Ha ha ha."）
_INTERJECTION_CHARS = set("哈呵嘿嘻咳噗嗯啊哦噢喔额呃唉哎诶喂咦呀哇呜唔呐哪啦咯哼嗨哟呦嚯嘻呼呦")
_LATIN_INTERJECTION_RE = re.compile(
    r"^(?:h+a+)+$|^a+h+$|^o+h+$|^o+h+o+h+$|^e+m+$|^h+m+$|^o+k(?:ay)?$|^w+o+w+$|^y+e+a+h?$|^u+m+$|^h+e+y+$|^h+a+w+$"
)


def normalize_transcript(text: str) -> str:
    return _PUNCT_RE.sub("", (text or "").lower())


def is_non_speech_interjection(text: str) -> bool:
    """笑声/咳嗽/感叹等非提问类拟声转写（不应触发 AI 回答）。"""
    norm = normalize_transcript(text)
    if not norm:
        return True
    if _LATIN_INTERJECTION_RE.match(norm):
        return True
    return all(ch in _INTERJECTION_CHARS for ch in norm)


def is_filler_transcript(text: str) -> bool:
    norm = normalize_transcript(text)
    if not norm or norm in _FILLERS:
        return True
    # 单字转写（"哦" "嗯" 之外的单字）基本是环境音/鼠标点击，不可能是有意提问
    if len(norm) <= 1:
        return True
    return is_non_speech_interjection(text)


def is_echo_of(text: str, spoken_text: str) -> bool:
    """判断转写文本是否高度像某句 AI 播报的回声。"""
    norm = normalize_transcript(text)
    spoken = normalize_transcript(spoken_text)
    if not norm or not spoken:
        return False
    if len(norm) <= 2:
        return norm in spoken
    if norm in spoken or spoken in norm:
        return True
    common = sum((Counter(norm) & Counter(spoken)).values())
    return common / max(1, len(norm)) >= 0.85


def should_ignore_transcript(text: str, recent_spoken: list[str] | None = None) -> bool:
    """转写结果是否为无意义语气词或 AI 自身播报的回声（应忽略）。"""
    if is_filler_transcript(text):
        return True
    for spoken in recent_spoken or []:
        if is_echo_of(text, spoken):
            return True
    return False
