"""轻量 OCR 读取封装（可选接入 RapidOCR）。

只负责把裁剪出来的小区域（时钟、KDA、金钱）转成结构化数字。
"""

from __future__ import annotations

import re
from typing import Any


def parse_match_clock(text: str) -> float | None:
    """从 OCR 文本解析游戏时钟 MM:SS -> 秒（兼容 OCR 把冒号识别成 · . • 的情况）。"""
    m = re.search(r"(\d{1,2})\s*[:：.·•]\s*(\d{2})", text)
    if not m:
        return None
    minutes, seconds = int(m.group(1)), int(m.group(2))
    return float(minutes * 60 + seconds)


def parse_kda(text: str) -> tuple[int, int, int] | None:
    """解析 K/D/A 数字（兼容 "5/2/7"、"5 2 7" 以及带图标间隔的 OCR 输出）。"""
    m = re.search(r"(\d{1,2})\s*[/\\|]\s*(\d{1,2})\s*[/\\|]\s*(\d{1,2})", text)
    if not m:
        m = re.search(r"(\d{1,2})\D+(\d{1,2})\D+(\d{1,2})", text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def parse_gold(text: str) -> int | None:
    """解析当前金钱数字。"""
    digits = re.findall(r"\d+", text.replace(",", ""))
    if not digits:
        return None
    return int("".join(digits))


def parse_hp(text: str) -> tuple[int, int] | None:
    """解析血量文本 "517/517" 或 "517 517" -> (当前, 最大)。"""
    m = re.search(r"(\d{1,5})\D+(\d{1,5})", text)
    if not m:
        return None
    cur, mx = int(m.group(1)), int(m.group(2))
    if mx <= 0 or cur > mx * 2:
        return None
    return cur, mx


def parse_team_kills(text: str) -> int | None:
    """解析"我方：N/60"中的 N（我方团队击杀数 = 敌方累计阵亡数）。"""
    m = re.search(r"(\d{1,3})\s*/\s*\d{1,3}", text)
    if m:
        return int(m.group(1))
    digits = re.findall(r"\d+", text)
    return int(digits[0]) if digits else None


class OcrReader:
    """懒加载 OCR 引擎（优先 rapidocr 3.x，兼容旧版 rapidocr_onnxruntime），未安装时返回空串。"""

    def __init__(self) -> None:
        self._engine: Any = None
        self._api: str = ""
        self._attempted = False

    def _ensure_engine(self) -> Any:
        if self._attempted:
            return self._engine
        self._attempted = True
        try:
            from rapidocr import RapidOCR

            self._engine = RapidOCR()
            self._api = "v3"
            return self._engine
        except ImportError:
            pass
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
            self._api = "v1"
        except ImportError:
            self._engine = None
        return self._engine

    def read_text(self, image: Any, upscale: int = 1) -> str:
        """识别图像文字；小号字（如 KDA 数字）可传 upscale=3 放大后再识别。"""
        engine = self._ensure_engine()
        if engine is None or image is None:
            return ""
        if upscale > 1:
            import cv2

            image = cv2.resize(
                image,
                (image.shape[1] * upscale, image.shape[0] * upscale),
                interpolation=cv2.INTER_CUBIC,
            )
        if self._api == "v3":
            # rapidocr 3.x 返回 RapidOCROutput，无文字时返回 None
            out = engine(image)
            txts = getattr(out, "txts", None) if out is not None else None
            if not txts:
                return ""
            return " ".join(str(t) for t in txts if t)
        result, _ = engine(image)
        if not result:
            return ""
        return " ".join(item[1] for item in result if len(item) >= 2)
