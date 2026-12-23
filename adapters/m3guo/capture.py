"""双速抓屏与相对比例 ROI 裁剪工具。

支持按窗口宽高百分比裁剪，自动适配 1080p / 2K / 4K 等不同分辨率。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any


DEFAULT_PROFILE_PATH = Path(__file__).with_name("roi_profiles.json")


def load_roi_profile(profile_name: str = "default", path: Path | None = None) -> dict[str, dict[str, float]]:
    cfg_path = path or DEFAULT_PROFILE_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    profile = data.get(profile_name) or data.get("default") or {}
    return dict(profile.get("regions", {}))


def list_roi_profiles(path: Path | None = None) -> list[str]:
    cfg_path = path or DEFAULT_PROFILE_PATH
    if not cfg_path.exists():
        return []
    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data.keys())


def save_roi_profile(
    profile_name: str,
    regions: dict[str, dict[str, float]],
    description: str = "",
    path: Path | None = None,
) -> Path:
    """将标定好的归一化 ROI 坐标按 {模式}_{分辨率} 缓存写入 JSON。"""
    cfg_path = path or DEFAULT_PROFILE_PATH
    data: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    data[profile_name] = {
        "description": description or f"自动保存的 ROI 配置 ({profile_name})",
        "regions": regions,
    }
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return cfg_path


def crop_region(frame: Any, region: dict[str, float]) -> Any:
    """按相对比例 (x, y, w, h) 裁剪 OpenCV/NumPy 图像。"""
    h, w = frame.shape[:2]
    x1 = max(0, int(w * region["x"]))
    y1 = max(0, int(h * region["y"]))
    x2 = min(w, int(w * (region["x"] + region["w"])))
    y2 = min(h, int(h * (region["y"] + region["h"])))
    return frame[y1:y2, x1:x2]


class ScreenCapturer:
    """基于 mss 的轻量外置屏幕捕获（仅在安装了 mss 时可用）。

    支持两种模式：
    - window_title 非空且在 Windows 下找到对应窗口：只抓游戏客户区（窗口化游戏也能按 2560x1440 等真实分辨率标定）；
    - 否则回退为抓取整块 monitor_index 显示器画面。

    性能优化：
    - 缓存匹配到的游戏窗口句柄 hwnd，避免每帧调用 EnumWindows；
    - 游戏窗口最小化时置 `is_minimized=True` 并直接跳过抓屏（0% 抓屏开销）；
    - 提供 `grab_normalized_region()` 支持对局快通道只抓小地图/血条小区域（像素带宽降低 ~96%）。
    """

    def __init__(self, monitor_index: int = 1, window_title: str = "") -> None:
        self._monitor_index = monitor_index
        self._window_title = window_title.strip()
        self._sct: Any = None
        self._cached_hwnd: int = 0
        self._last_hwnd_scan: float = 0.0
        self.last_region: dict[str, int] | None = None
        self.is_minimized: bool = False

    def _window_region_from_hwnd(self, hwnd: int) -> dict[str, int] | None:
        import ctypes
        import ctypes.wintypes as wt

        user32 = ctypes.windll.user32
        if not hwnd or not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
            return None
        if user32.IsIconic(hwnd):
            self.is_minimized = True
            return None
        rc = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rc))
        pt = wt.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        w, h = rc.right - rc.left, rc.bottom - rc.top
        if w > 100 and h > 100:
            self.is_minimized = False
            return {"left": pt.x, "top": pt.y, "width": w, "height": h}
        return None

    def _find_window_region(self) -> dict[str, int] | None:
        if not self._window_title or sys.platform != "win32":
            self.is_minimized = False
            return None
        import ctypes
        import ctypes.wintypes as wt

        # 快路径：直接复查缓存的 hwnd，避免每帧 EnumWindows
        if self._cached_hwnd:
            cached = self._window_region_from_hwnd(self._cached_hwnd)
            if cached is not None or self.is_minimized:
                return cached
            self._cached_hwnd = 0

        now = time.monotonic()
        if (now - self._last_hwnd_scan) < 2.0 and not self._cached_hwnd:
            return None
        self._last_hwnd_scan = now

        user32 = ctypes.windll.user32
        found: list[tuple[int, int, dict[str, int], bool]] = []
        target = self._window_title.lower()

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
        def _enum(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            n = user32.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if target not in buf.value.lower():
                return True
            if user32.IsIconic(hwnd):
                found.append((0, int(hwnd), {"left": 0, "top": 0, "width": 0, "height": 0}, True))
                return True
            rc = wt.RECT()
            user32.GetClientRect(hwnd, ctypes.byref(rc))
            pt = wt.POINT(0, 0)
            user32.ClientToScreen(hwnd, ctypes.byref(pt))
            w, h = rc.right - rc.left, rc.bottom - rc.top
            if w > 100 and h > 100:
                found.append((w * h, int(hwnd), {"left": pt.x, "top": pt.y, "width": w, "height": h}, False))
            return True

        user32.EnumWindows(_enum, 0)
        if not found:
            self.is_minimized = False
            return None
        found.sort(key=lambda item: item[0], reverse=True)
        _area, hwnd, rect, minimized = found[0]
        self._cached_hwnd = hwnd
        self.is_minimized = minimized
        return None if minimized else rect

    def _ensure_sct(self) -> tuple[Any, Any]:
        try:
            import mss
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("实时抓屏需要安装可选依赖：pip install -e '.[vision]'") from exc
        if self._sct is None:
            factory = getattr(mss, "MSS", None) or mss.mss
            self._sct = factory()
        return self._sct, np

    def _resolve_base_region(self, sct: Any) -> dict[str, int] | None:
        region = self._find_window_region() if self._window_title else None
        if self.is_minimized:
            return None
        if region is None:
            region = dict(sct.monitors[self._monitor_index])
        self.last_region = region
        return region

    @staticmethod
    def _raw_to_bgr(raw: Any, np: Any) -> Any:
        # 减少一次全帧 BGRA 数组拷贝：直接从 buffer 切片取 3 通道并复制紧凑 BGR
        bgra = np.frombuffer(raw.bgra, dtype=np.uint8).reshape((raw.height, raw.width, 4))
        return np.ascontiguousarray(bgra[:, :, :3])

    def grab(self) -> Any:
        sct, np = self._ensure_sct()
        region = self._resolve_base_region(sct)
        if region is None:
            return None
        raw = sct.grab(region)
        return self._raw_to_bgr(raw, np)

    def grab_normalized_region(self, region: dict[str, float]) -> Any:
        """只抓取游戏窗口内的单个归一化 ROI 子区域（大幅减少内存与抓屏带宽）。"""
        sct, np = self._ensure_sct()
        base = self._resolve_base_region(sct)
        if base is None:
            return None
        bw, bh = base["width"], base["height"]
        left = base["left"] + max(0, int(bw * region["x"]))
        top = base["top"] + max(0, int(bh * region["y"]))
        right = base["left"] + min(bw, int(bw * (region["x"] + region["w"])))
        bottom = base["top"] + min(bh, int(bh * (region["y"] + region["h"])))
        if right <= left or bottom <= top:
            return None
        raw = sct.grab({"left": left, "top": top, "width": right - left, "height": bottom - top})
        return self._raw_to_bgr(raw, np)

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
