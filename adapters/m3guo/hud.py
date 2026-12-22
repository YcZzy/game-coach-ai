"""第一视角 HUD 像素测量工具（不依赖 OCR，走快通道）。

目前用于血量条：通过 HSV 颜色阈值找到绿色/红色血条填充段，按已标定的
满血左右边界换算血量比例，单帧耗时 <1ms，可随快通道每帧执行。
"""

from __future__ import annotations

from typing import Any


# HSV 阈值（OpenCV 的 H 范围是 0~179）
_GREEN_HSV = ((35, 80, 110), (88, 255, 255))
_RED_HSV_RANGES = (
    ((0, 90, 120), (8, 255, 255)),
    ((170, 90, 120), (179, 255, 255)),
)


def _color_mask(hsv: Any, ranges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]) -> Any:
    import cv2
    import numpy as np

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, lo, hi)
    return mask


def measure_bar_ratio(
    frame: Any,
    region: dict[str, float],
    color: str = "green",
    min_column_px: int = 3,
    min_span_px: int = 8,
) -> float | None:
    """测量血条填充比例 (0.0~1.0)。

    region 需含裁剪框 x/y/w/h（归一化）以及满血填充段的归一化左右边界
    fill_x0 / fill_x1。返回 None 表示当前 ROI 内没有检测到该颜色的血条
    （例如玩家阵亡、界面被遮挡或分辨率不匹配）。
    """
    if frame is None or "fill_x0" not in region or "fill_x1" not in region:
        return None
    import cv2

    from adapters.m3guo.capture import crop_region

    h, w = frame.shape[:2]
    crop = crop_region(frame, region)
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    if color == "green":
        mask = _color_mask(hsv, (_GREEN_HSV,))
    elif color == "red":
        mask = _color_mask(hsv, _RED_HSV_RANGES)
    else:
        raise ValueError(f"unsupported bar color: {color}")

    col_counts = (mask > 0).sum(axis=0)
    cols = col_counts >= min_column_px
    if not cols.any():
        return None
    xs = cols.nonzero()[0]
    span_px = int(xs.max() - xs.min() + 1)
    if span_px < min_span_px:
        return None

    # 用已标定的满血区间换算比例，避免左侧圆角/描边导致起点漂移
    roi_x0 = int(w * region["x"])
    right_px = roi_x0 + int(xs.max())
    full_left = region["fill_x0"] * w
    full_right = region["fill_x1"] * w
    if full_right <= full_left:
        return None
    ratio = (right_px - full_left) / (full_right - full_left)
    return max(0.0, min(1.0, float(ratio)))
