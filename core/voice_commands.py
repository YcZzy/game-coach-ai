"""高频语音控制指令解析与播报控制状态（纯标准库，零依赖）。

支持对局免手操作：
- 静音/恢复：安静一分钟 / 闭嘴 / 静音 / 恢复播报 / 可以说了
- 播报密度：只报危险 / 少说点 / 话多一点 / 全部播报
- 重播上句：再说一遍 / 刚才说什么 / 重复一遍
- 切换人设：切换老哥 / 切换教练 / 切换陪玩
- 记录已购装备：我买了跳石 / 出了青钢枪
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import threading
import time

from core.events import EventPriority

_PERSONA_SWITCH_MAP = {
    "老哥": "bro",
    "bro": "bro",
    "教练": "coach",
    "coach": "coach",
    "陪玩": "companion",
    "companion": "companion",
}

_CN_NUM = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "半": 0.5,
}


@dataclass(slots=True)
class VoiceCommand:
    kind: str  # switch_persona | mute | quiet | unmute | verbosity | replay | item_owned | status | highlights | recap | set_preference | pet_toggle
    value: str = ""
    seconds: float = 0.0
    max_priority: EventPriority | None = None
    note_key: str = ""


class CoachControlState:
    """线程安全的播报控制状态：静音窗口、优先级上限、上一句重播。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._muted_until: float = 0.0
        self._quiet_until: float = 0.0
        self._max_priority: EventPriority = EventPriority.P3_EMOTION
        self._last_spoken: str = ""

    @property
    def max_priority(self) -> EventPriority:
        with self._lock:
            return self._max_priority

    @property
    def last_spoken(self) -> str:
        with self._lock:
            return self._last_spoken

    def set_last_spoken(self, text: str) -> None:
        clean = str(text or "").strip()
        if clean:
            with self._lock:
                self._last_spoken = clean

    def mute_for(self, seconds: float, now: float | None = None) -> None:
        """硬静音：指定时间内静音全部播报（含 P0）。"""
        ts = time.time() if now is None else now
        with self._lock:
            self._muted_until = max(self._muted_until, ts + max(5.0, float(seconds)))

    def quiet_for(self, seconds: float, now: float | None = None) -> None:
        """软安静：抑制 P1–P3 播报，但保留 P0 致命危险提醒。"""
        ts = time.time() if now is None else now
        with self._lock:
            self._quiet_until = max(self._quiet_until, ts + max(5.0, float(seconds)))

    def unmute(self) -> None:
        with self._lock:
            self._muted_until = 0.0
            self._quiet_until = 0.0

    def is_muted(self, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        with self._lock:
            return ts < self._muted_until

    def is_quiet(self, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        with self._lock:
            return ts < self._quiet_until

    def set_max_priority(self, prio: EventPriority) -> None:
        with self._lock:
            self._max_priority = prio

    def should_speak(self, priority: EventPriority, now: float | None = None) -> bool:
        """硬静音期全部静默；软安静期仅放行 P0 紧急预警；其余按播报密度过滤。"""
        ts = time.time() if now is None else now
        with self._lock:
            if ts < self._muted_until:
                return False
            if ts < self._quiet_until:
                return priority == EventPriority.P0_EMERGENCY
            return int(priority) <= int(self._max_priority)


def _parse_duration_sec(text: str, default_sec: float = 60.0) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(分钟|分|秒)", text)
    if m:
        num = float(m.group(1))
        return num * 60.0 if "分" in m.group(2) else num
    m_cn = re.search(r"([一二两三四五半])\s*(分钟|分|秒)", text)
    if m_cn:
        num = float(_CN_NUM.get(m_cn.group(1), 1))
        return num * 60.0 if "分" in m_cn.group(2) else num
    return default_sec


def parse_voice_command(text: str) -> VoiceCommand | None:
    """识别高频免手控制指令；普通提问返回 None。"""
    s = str(text or "").strip().strip("。！!？?")
    if not s:
        return None
    low = s.lower()

    if "切换" in s:
        target = next((pid for kw, pid in _PERSONA_SWITCH_MAP.items() if kw in low), None)
        if target:
            return VoiceCommand(kind="switch_persona", value=target)
    m_sw = re.search(r"换成?(老哥|教练|陪玩|bro|coach|companion)", low)
    if m_sw:
        target = _PERSONA_SWITCH_MAP.get(m_sw.group(1))
        if target:
            return VoiceCommand(kind="switch_persona", value=target)

    if any(w in s for w in ("恢复播报", "取消静音", "解除静音", "可以说了", "继续说", "说话吧")):
        return VoiceCommand(kind="unmute")

    # 播报密度词（如“安静点”）必须排在通用静音词（“安静”）之前，否则会被截胡
    if any(w in s for w in ("只报危险", "只说危险", "只要危险", "紧急才说")):
        return VoiceCommand(kind="verbosity", value="danger_only", max_priority=EventPriority.P0_EMERGENCY)

    if any(w in s for w in ("少说点", "少说话", "安静点", "精简一点", "简洁点")):
        return VoiceCommand(kind="verbosity", value="concise", max_priority=EventPriority.P1_OBJECTIVE)

    if any(w in s for w in ("话多一点", "多说点", "全部播报", "正常播报", "恢复全部")):
        return VoiceCommand(kind="verbosity", value="full", max_priority=EventPriority.P3_EMOTION)

    # 软安静模式（保留 P0 危险预警，避免团战前随手说“安静一下”错过被抓提醒）
    if any(w in s for w in ("安静一下", "别吵", "团战安静", "暂时安静", "轻声点")):
        return VoiceCommand(kind="quiet", seconds=_parse_duration_sec(s, default_sec=60.0))

    if any(w in s for w in ("闭嘴", "彻底静音", "全静音", "静音", "别说话", "先别说", "停一下")) or (
        "安静" in s and not any(q in s for q in ("怎么", "如何", "打野", "补刀", "发育", "吗"))
    ):
        return VoiceCommand(kind="mute", seconds=_parse_duration_sec(s, default_sec=60.0))

    if any(w in s for w in ("再说一遍", "刚才说什么", "刚刚说什么", "重复一遍", "没听清")):
        return VoiceCommand(kind="replay")

    if any(w in s for w in ("性能状态", "内存占用", "查看状态", "软件状态", "系统状态", "卡不卡")):
        return VoiceCommand(kind="status")

    if any(w in s for w in ("刚才高光", "我的时刻", "回顾高光", "高光时刻", "最近高光", "高光记录")):
        return VoiceCommand(kind="highlights")

    if any(w in s for w in ("查看复盘", "上局复盘", "上局战报", "赛后复盘", "战报卡片", "最近战绩")):
        return VoiceCommand(kind="recap")

    if any(w in s for w in ("收起桌宠", "隐藏桌宠", "最小化桌宠")):
        return VoiceCommand(kind="pet_toggle", value="collapse")

    if any(w in s for w in ("显示桌宠", "展开桌宠", "打开桌宠")):
        return VoiceCommand(kind="pet_toggle", value="expand")

    m_name = re.search(r"(?:以后)?叫我([^\s，,。！!？?]{1,8})", s)
    if m_name:
        return VoiceCommand(kind="set_preference", note_key="称呼", value=m_name.group(1).strip())

    m_pref = re.search(r"(?:记住|记着)(?:我)?(?:喜欢|习惯|爱|主玩)?([^\s，,。！!？?]{2,20})", s)
    if m_pref:
        val = m_pref.group(1).strip()
        if val:
            return VoiceCommand(kind="set_preference", note_key="偏好", value=val)

    m_item = re.search(r"(?:我)?(?:已经)?(?:买了|出了|合了|做出来|做完了)([^\s，,。！!？?]{2,12})", s)
    if m_item:
        item = m_item.group(1).strip()
        if item and not any(bad in item for bad in ("什么", "啥", "哪个", "怎么", "吗", "还是", "或者", "好不好", "行不行", "呢")):
            return VoiceCommand(kind="item_owned", value=item)

    return None
