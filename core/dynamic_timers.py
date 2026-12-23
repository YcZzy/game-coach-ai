"""动态语音记时器（纯标准库，零依赖）。

由于《梦三国 2》娱乐模式大型 BOSS/神符刷新时间可能随版本微调（以局内 F9 为准），
支持玩家用语音/文字随时记时，例如：
- "炎魔刚打完" / "炎魔死了"
- "熊王刚刷" / "熊王打掉了"
- "神符刚刷" / "控完神符了"
- "记一下炎魔 3 分钟后刷"
- "对面交大了" / "记一下大招 90 秒"
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import threading
import time

from core.events import EventPriority, GameEvent

# 默认重生间隔（秒）：仅作语音“刚打完”时的便捷默认，玩家可显式说具体时间覆盖
DEFAULT_RESPAWN_SEC: dict[str, float] = {
    "炎魔": 300.0,
    "熊王": 300.0,
    "BOSS": 300.0,
    "神符": 120.0,
    "精元": 120.0,
    "野怪": 60.0,
    "对面大招": 60.0,
}

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "半": 0.5}


@dataclass(slots=True)
class DynamicTimer:
    label: str
    due_at: float
    warn_before_sec: float = 25.0
    warned: bool = False


def _extract_seconds(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(分钟|分|秒)", text)
    if m:
        num = float(m.group(1))
        return num * 60.0 if "分" in m.group(2) else num
    m_cn = re.search(r"([一二两三四五半])\s*(分钟|分|秒)", text)
    if m_cn:
        num = float(_CN_NUM.get(m_cn.group(1), 1))
        return num * 60.0 if "分" in m_cn.group(2) else num
    return None


def _extract_label(text: str) -> str:
    low = text.lower()
    if "炎魔" in text:
        return "炎魔"
    if "熊王" in text:
        return "熊王"
    if "神符" in text or "精元" in text:
        return "精元" if "精元" in text else "神符"
    if "野怪" in text:
        return "野怪"
    if "boss" in low or "首领" in text:
        return "BOSS"
    if "大招" in text or "交大" in text:
        return "对面大招"
    return ""


class DynamicTimerManager:
    """线程安全的动态记时器集合。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._timers: dict[str, DynamicTimer] = {}
        self.recorded_count = 0

    def try_record_from_text(self, text: str, now: float | None = None) -> DynamicTimer | None:
        """解析自然语音记时指令，命中则登记计时并返回 DynamicTimer，否则返回 None。"""
        s = str(text or "").strip()
        if not s:
            return None
        triggers = ("刚打完", "打完了", "打掉了", "死了", "刚刷", "控完了", "交大了", "交了大", "记一下", "计时", "提醒我", "后刷")
        if not any(t in s for t in triggers):
            return None
        label = _extract_label(s)
        if not label:
            return None
        duration = _extract_seconds(s)
        if duration is None:
            duration = DEFAULT_RESPAWN_SEC.get(label, 120.0)
        ts = time.time() if now is None else now
        warn_before = min(25.0, max(5.0, duration * 0.25))
        timer = DynamicTimer(label=label, due_at=ts + duration, warn_before_sec=warn_before, warned=False)
        with self._lock:
            self._timers[label] = timer
            self.recorded_count += 1
        return timer

    def poll_due(self, now: float | None = None) -> list[GameEvent]:
        """检查即将到期的计时器，每个只提醒一次；已到期清理。"""
        ts = time.time() if now is None else now
        events: list[GameEvent] = []
        with self._lock:
            expired: list[str] = []
            for label, t in self._timers.items():
                remain = t.due_at - ts
                if remain <= -5.0:
                    expired.append(label)
                    continue
                if not t.warned and remain <= t.warn_before_sec:
                    t.warned = True
                    events.append(
                        GameEvent(
                            game="m3guo",
                            event="boss_upcoming",
                            priority=EventPriority.P1_OBJECTIVE,
                            timestamp=ts,
                            dedupe_key=f"m3guo:dynamic_timer:{label}",
                            data={
                                "boss_name": label,
                                "remain_sec": max(1, int(round(remain))),
                                "source": "dynamic_timer",
                            },
                        )
                    )
            for label in expired:
                self._timers.pop(label, None)
        return events

    def summary(self, now: float | None = None) -> str:
        """生成当前活跃计时器摘要，供 LLM 问答参考。"""
        ts = time.time() if now is None else now
        with self._lock:
            if not self._timers:
                return ""
            parts = []
            for label, t in self._timers.items():
                remain = max(0, int(round(t.due_at - ts)))
                parts.append(f"{label}约{remain}秒后")
            return "动态计时：" + "、".join(parts)

    def clear(self) -> None:
        with self._lock:
            self._timers.clear()
