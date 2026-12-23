"""P0-P3 优先级冷却队列。

解决游戏内 1 秒内同时触发多个事件导致 AI 变成话痨的问题：
1. 同类事件在冷却期内直接丢弃；
2. 高优先级事件（如 P0 防抓预警）可抢占排在最前并发出打断信号；
3. 队满时优先淘汰低优先级旧事件。
"""

from __future__ import annotations

import heapq
import time

from core.events import EventPriority, GameEvent


class EventPriorityQueue:
    """带冷却去重、抢占标记与激战静默窗口的优先级队列。"""

    def __init__(self, max_size: int = 8, emergency_quiet_sec: float = 0.0) -> None:
        self._max_size = max(1, max_size)
        self._heap: list[tuple[int, float, int, GameEvent]] = []
        self._seq = 0
        self._last_emitted: dict[str, float] = {}
        self._quiet_until: float = 0.0
        self._emergency_quiet_sec = max(0.0, float(emergency_quiet_sec))
        self.dropped_count = 0

    def _prune_cooldowns(self, now: float, max_age_sec: float = 300.0) -> None:
        if len(self._last_emitted) <= 64:
            return
        cutoff = now - max_age_sec
        self._last_emitted = {k: v for k, v in self._last_emitted.items() if v >= cutoff}

    def push(self, event: GameEvent, now: float | None = None) -> tuple[bool, bool]:
        """尝试入队。

        返回:
            (accepted, should_interrupt)
            - accepted: 是否通过冷却去重并成功入队
            - should_interrupt: 是否应该打断当前正在播报的语音
        """
        ts = event.timestamp if now is None else now
        # P0 紧急预警后的短静默窗口：抑制低优先级 P2/P3 废话，避免激战时干扰玩家
        if (
            self._emergency_quiet_sec > 0.0
            and ts < self._quiet_until
            and int(event.priority) >= int(EventPriority.P2_ADVICE)
        ):
            self.dropped_count += 1
            return False, False

        key = event.key()
        last = self._last_emitted.get(key)
        if last is not None and (ts - last) < event.cooldown_sec:
            self.dropped_count += 1
            return False, False

        self._seq += 1
        heapq.heappush(self._heap, (int(event.priority), ts, self._seq, event))
        self._last_emitted[key] = ts
        self._prune_cooldowns(ts)

        if len(self._heap) > self._max_size:
            # 淘汰优先级最低（数字最大）的事件
            worst_idx = max(range(len(self._heap)), key=lambda i: (self._heap[i][0], -self._heap[i][1]))
            self._heap.pop(worst_idx)
            heapq.heapify(self._heap)
            self.dropped_count += 1

        should_interrupt = event.priority == EventPriority.P0_EMERGENCY
        if should_interrupt and self._emergency_quiet_sec > 0.0:
            self._quiet_until = max(self._quiet_until, ts + self._emergency_quiet_sec)
        return True, should_interrupt

    def pop(self) -> GameEvent | None:
        if not self._heap:
            return None
        _, _, _, event = heapq.heappop(self._heap)
        return event

    def clear(self) -> None:
        self._heap.clear()

    def reset_cooldowns(self) -> None:
        self._last_emitted.clear()
        self._quiet_until = 0.0

    def __len__(self) -> int:
        return len(self._heap)
