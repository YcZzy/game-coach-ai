"""轻量性能与低内存调度器（纯 Python 标准库，零第三方依赖）。

目标：
- 最大程度降低对《梦三国 2》帧率与 CPU 调度的干扰（降低自身进程优先级）；
- 根据界面状态自适应采样率（最小化时 0% 抓帧，大厅低频，选人中频，对局全速）；
- 在离开选人/结束对局后主动释放缓存并归还工作集内存；
- 提供轻量的内存与耗时统计，方便玩家随时查看占用情况。
"""

from __future__ import annotations

from collections import deque
import ctypes
import gc
import os
import sys
import time
from typing import Any


def enable_dpi_awareness() -> bool:
    """在 Windows 下声明进程 DPI 感知，避免 125%/150% 缩放导致抓屏坐标与桌宠位置漂移。

    优先尝试 Per-Monitor V2，失败时回退到旧版 SetProcessDPIAware；非 Windows 直接返回 False。
    """
    if sys.platform != "win32":
        return False
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32 = ctypes.windll.user32
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return True
    except Exception:
        pass
    try:
        shcore = ctypes.windll.shcore
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        if shcore.SetProcessDpiAwareness(2) == 0:
            return True
    except Exception:
        pass
    try:
        return bool(ctypes.windll.user32.SetProcessDPIAware())
    except Exception:
        return False


def _win_current_process() -> tuple[Any, Any]:
    """返回 (kernel32, 当前进程伪句柄)。

    注意：GetCurrentProcess 返回 HANDLE(-1)，在 64 位下若未声明 restype=wintypes.HANDLE，
    ctypes 会按默认 c_int 返回 -1，再次传参时被截断为 32 位 0x00000000FFFFFFFF 导致
    API 报 ERROR_INVALID_HANDLE（优先级/内存回收/内存统计全部静默失效）。
    """
    import ctypes
    import ctypes.wintypes as wt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wt.HANDLE
    return k32, k32.GetCurrentProcess()


def lower_process_priority() -> bool:
    """将当前助手进程设为低于正常优先级（仅作用于自身进程，绝不触碰游戏进程）。

    Windows 下设为 BELOW_NORMAL_PRIORITY_CLASS，确保游戏主进程永远优先获得 CPU 时间片；
    POSIX 下尝试温和提升 nice 值。失败时安静返回 False。
    """
    if sys.platform == "win32":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            k32, handle = _win_current_process()
            set_prio = k32.SetPriorityClass
            set_prio.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            set_prio.restype = ctypes.c_int
            return bool(set_prio(handle, BELOW_NORMAL_PRIORITY_CLASS))
        except Exception:
            return False
    try:
        os.nice(5)
        return True
    except Exception:
        return False


def get_process_memory_mb() -> float:
    """读取当前进程物理内存占用（RSS，单位 MB）。失败返回 0.0。"""
    if sys.platform == "win32":
        try:
            import ctypes
            import ctypes.wintypes as wt

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD),
                    ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32, handle = _win_current_process()
            func = getattr(k32, "K32GetProcessMemoryInfo", None)
            if func is None:
                func = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
            func.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
            func.restype = wt.BOOL
            if func(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS 返回 bytes，Linux 返回 KB
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        return 0.0


def trim_process_memory(*, empty_working_set: bool = False) -> int:
    """回收 Python 垃圾；仅在显式开启时调用 EmptyWorkingSet（避免新局开始时触发冷缺页抖动）。"""
    collected = gc.collect()
    if empty_working_set and sys.platform == "win32":
        try:
            import ctypes
            import ctypes.wintypes as wt

            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            empty_ws = psapi.EmptyWorkingSet
            empty_ws.argtypes = [wt.HANDLE]
            empty_ws.restype = wt.BOOL
            _k32, handle = _win_current_process()
            empty_ws(handle)
        except Exception:
            pass
    return collected


def adaptive_capture_interval(
    screen_state: Any,
    in_match: bool,
    *,
    fast_fps: float = 2.5,
    draft_fps: float = 0.6,
    idle_fps: float = 0.4,
    window_minimized: bool = False,
    minimized_interval_sec: float = 1.2,
) -> float:
    """根据当前界面与窗口状态计算自适应采样间隔（秒）。"""
    if window_minimized:
        return max(0.5, float(minimized_interval_sec))
    if in_match:
        return 1.0 / max(0.5, float(fast_fps))
    state_val = getattr(screen_state, "value", str(screen_state or "")).lower()
    if state_val == "hero_select":
        return 1.0 / max(0.2, float(draft_fps))
    return 1.0 / max(0.15, float(idle_fps))


class PerfMonitor:
    """极轻量运行期性能统计器（固定大小环形缓冲，几乎零内存开销）。"""

    def __init__(self, window_size: int = 30) -> None:
        size = max(5, int(window_size))
        self._grab_ms: deque[float] = deque(maxlen=size)
        self._process_ms: deque[float] = deque(maxlen=size)
        self.frames_total = 0
        self.frames_skipped_static = 0
        self.frames_skipped_minimized = 0
        self.roi_grabs = 0
        self.full_grabs = 0
        self._started_at = time.monotonic()

    def record_frame(
        self,
        *,
        grab_ms: float = 0.0,
        process_ms: float = 0.0,
        roi_only: bool = False,
        skipped_static: bool = False,
    ) -> None:
        self.frames_total += 1
        if grab_ms > 0.0:
            self._grab_ms.append(grab_ms)
        if process_ms > 0.0:
            self._process_ms.append(process_ms)
        if roi_only:
            self.roi_grabs += 1
        else:
            self.full_grabs += 1
        if skipped_static:
            self.frames_skipped_static += 1

    def record_minimized_skip(self) -> None:
        self.frames_skipped_minimized += 1

    @property
    def avg_grab_ms(self) -> float:
        return (sum(self._grab_ms) / len(self._grab_ms)) if self._grab_ms else 0.0

    @property
    def avg_process_ms(self) -> float:
        return (sum(self._process_ms) / len(self._process_ms)) if self._process_ms else 0.0

    def snapshot(self) -> dict[str, Any]:
        return {
            "ram_mb": round(get_process_memory_mb(), 1),
            "avg_grab_ms": round(self.avg_grab_ms, 1),
            "avg_process_ms": round(self.avg_process_ms, 1),
            "frames_total": self.frames_total,
            "frames_skipped_static": self.frames_skipped_static,
            "frames_skipped_minimized": self.frames_skipped_minimized,
            "roi_grabs": self.roi_grabs,
            "full_grabs": self.full_grabs,
            "uptime_sec": int(max(0.0, time.monotonic() - self._started_at)),
        }

    def format_brief(self) -> str:
        s = self.snapshot()
        return (
            f"内存约 {s['ram_mb']:.0f}MB，抓屏 {s['avg_grab_ms']:.1f}ms，"
            f"识别 {s['avg_process_ms']:.1f}ms，省帧 {s['frames_skipped_static']} 次"
        )
