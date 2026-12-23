"""对局 60 秒事件黑匣子（纯标准库，零依赖）。

用于记录最近 60 秒的关键状态快照与战术事件，并在玩家阵亡瞬间冻结因果摘要，
支撑“我刚才为什么死了”“刚才那波怎么打更好”等高含金量复盘问答。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any


@dataclass(slots=True)
class TimelineEntry:
    ts: float
    match_time_sec: float
    hp_ratio: float
    gold: int
    kda: tuple[int, int, int]
    enemies_near: tuple[str, ...] = ()
    missing_over_thresh: tuple[str, ...] = ()
    allies_near: int = 0
    camera_away: bool = False
    event_name: str = ""
    detail: str = ""


@dataclass(slots=True)
class DeathAutopsy:
    ts: float
    match_time_sec: float
    gold_unspent: int
    enemies_near: tuple[str, ...]
    missing_enemies: tuple[str, ...]
    camera_away: bool
    had_warning: bool
    warning_detail: str
    allies_near: int
    summary: str


class TimelineBuffer:
    """线程安全的 60 秒环形状态/事件缓冲区。"""

    def __init__(self, max_sec: float = 60.0, maxlen: int = 120) -> None:
        self.max_sec = max(10.0, float(max_sec))
        self._lock = threading.RLock()
        self._entries: deque[TimelineEntry] = deque(maxlen=max(20, int(maxlen)))
        self._last_sample_ts = -1e9
        self._last_death: DeathAutopsy | None = None

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
            self._last_sample_ts = -1e9
            self._last_death = None

    def _prune(self, now: float) -> None:
        cutoff = now - self.max_sec
        while self._entries and self._entries[0].ts < cutoff:
            self._entries.popleft()

    def record_snapshot(
        self,
        *,
        ts: float | None = None,
        match_time_sec: float = 0.0,
        hp_ratio: float = 1.0,
        gold: int = 0,
        kda: tuple[int, int, int] = (0, 0, 0),
        enemies_near: list[str] | tuple[str, ...] = (),
        missing_over_thresh: list[str] | tuple[str, ...] = (),
        allies_near: int = 0,
        camera_away: bool = False,
        min_interval_sec: float = 1.0,
    ) -> None:
        now = time.time() if ts is None else float(ts)
        with self._lock:
            if (now - self._last_sample_ts) < min_interval_sec:
                return
            self._last_sample_ts = now
            self._entries.append(
                TimelineEntry(
                    ts=now,
                    match_time_sec=float(match_time_sec),
                    hp_ratio=float(hp_ratio),
                    gold=int(gold),
                    kda=(int(kda[0]), int(kda[1]), int(kda[2])),
                    enemies_near=tuple(str(x) for x in enemies_near[:5]),
                    missing_over_thresh=tuple(str(x) for x in missing_over_thresh[:5]),
                    allies_near=int(allies_near),
                    camera_away=bool(camera_away),
                )
            )
            self._prune(now)

    def record_event(
        self,
        event_name: str,
        *,
        detail: str = "",
        ts: float | None = None,
        match_time_sec: float = 0.0,
        hp_ratio: float = 1.0,
        gold: int = 0,
        kda: tuple[int, int, int] = (0, 0, 0),
        enemies_near: list[str] | tuple[str, ...] = (),
        missing_over_thresh: list[str] | tuple[str, ...] = (),
        allies_near: int = 0,
        camera_away: bool = False,
    ) -> None:
        now = time.time() if ts is None else float(ts)
        with self._lock:
            self._entries.append(
                TimelineEntry(
                    ts=now,
                    match_time_sec=float(match_time_sec),
                    hp_ratio=float(hp_ratio),
                    gold=int(gold),
                    kda=(int(kda[0]), int(kda[1]), int(kda[2])),
                    enemies_near=tuple(str(x) for x in enemies_near[:5]),
                    missing_over_thresh=tuple(str(x) for x in missing_over_thresh[:5]),
                    allies_near=int(allies_near),
                    camera_away=bool(camera_away),
                    event_name=str(event_name),
                    detail=str(detail)[:120],
                )
            )
            self._prune(now)
            if event_name == "player_death":
                self._last_death = self._build_autopsy_locked(now, window_sec=15.0)

    def _build_autopsy_locked(self, now: float, window_sec: float = 15.0) -> DeathAutopsy:
        recent = [e for e in self._entries if (now - e.ts) <= window_sec]
        latest = recent[-1] if recent else TimelineEntry(now, 0.0, 0.0, 0, (0, 0, 0))
        enemies_seen: list[str] = []
        missing_seen: list[str] = []
        camera_away = False
        had_warning = False
        warning_detail = ""
        min_allies = latest.allies_near
        for e in recent:
            for nm in e.enemies_near:
                if nm and nm not in enemies_seen:
                    enemies_seen.append(nm)
            for nm in e.missing_over_thresh:
                if nm and nm not in missing_seen:
                    missing_seen.append(nm)
            if e.camera_away:
                camera_away = True
            if e.event_name in {"gank_warning", "gank_danger_near", "low_hp_retreat"}:
                had_warning = True
                warning_detail = e.detail or e.event_name
            min_allies = min(min_allies, e.allies_near)

        reasons: list[str] = []
        if camera_away:
            reasons.append("死前存在切屏离开本体视角")
        if enemies_seen:
            reasons.append(f"附近出现{'、'.join(enemies_seen[:3])}")
        elif missing_seen:
            reasons.append(f"死前{'、'.join(missing_seen[:3])}已失踪超时")
        if min_allies <= 0:
            reasons.append("身边无队友支援")
        if had_warning:
            reasons.append(f"此前已触发预警（{warning_detail}）")
        if latest.gold >= 3000:
            reasons.append(f"身上攒了{latest.gold}金未花掉转化战力")

        mm, ss = divmod(int(latest.match_time_sec), 60)
        head = f"最近一次阵亡（{mm:02d}:{ss:02d}）"
        summary = f"{head}：{'，'.join(reasons)}。" if reasons else f"{head}：黑匣子未采集到足够异常信号，注意回看走位与先手距离。"
        return DeathAutopsy(
            ts=now,
            match_time_sec=latest.match_time_sec,
            gold_unspent=latest.gold,
            enemies_near=tuple(enemies_seen),
            missing_enemies=tuple(missing_seen),
            camera_away=camera_away,
            had_warning=had_warning,
            warning_detail=warning_detail,
            allies_near=min_allies,
            summary=summary,
        )

    @property
    def last_death(self) -> DeathAutopsy | None:
        with self._lock:
            return self._last_death

    def recent_summary(self, window_sec: float = 20.0, now: float | None = None) -> str:
        ts = time.time() if now is None else float(now)
        with self._lock:
            rows = [e for e in self._entries if (ts - e.ts) <= window_sec and e.event_name]
        if not rows:
            return ""
        return "；".join(f"{e.event_name}({e.detail})" if e.detail else e.event_name for e in rows[-5:])

    def snapshot_list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "ts": e.ts,
                    "match_time_sec": e.match_time_sec,
                    "hp_ratio": e.hp_ratio,
                    "gold": e.gold,
                    "event_name": e.event_name,
                    "camera_away": e.camera_away,
                }
                for e in self._entries
            ]
