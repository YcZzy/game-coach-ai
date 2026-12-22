"""双速抓屏与相对比例 ROI 裁剪工具。

支持按窗口宽高百分比裁剪，自动适配 1080p / 2K / 4K 等不同分辨率。
"""

from __future__ import annotations

import json
from pathlib import Path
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
    """基于 mss 的轻量外置屏幕捕获（仅在安装了 mss 时可用）。"""

    def __init__(self, monitor_index: int = 1) -> None:
        self._monitor_index = monitor_index
        self._sct: Any = None

    def grab(self) -> Any:
        try:
            import mss
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("实时抓屏需要安装可选依赖：pip install -e '.[vision]'") from exc

        if self._sct is None:
            self._sct = mss.mss()
        monitor = self._sct.monitors[self._monitor_index]
        raw = self._sct.grab(monitor)
        return np.array(raw)[:, :, :3]  # BGRA -> BGR
