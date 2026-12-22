"""轻量 OCR 读取封装（可选接入 RapidOCR）。

只负责把裁剪出来的小区域（时钟、KDA、金钱）转成结构化数字。
"""

from __future__ import annotations

import re
from typing import Any


def parse_match_clock(text: str) -> float | None:
    """从 OCR 文本解析游戏时钟 MM:SS -> 秒。"""
    m = re.search(r"(\d{1,2})\s*[:：]\s*(\d{2})", text)
    if not m:
        return None
    minutes, seconds = int(m.group(1)), int(m.group(2))
    return float(minutes * 60 + seconds)


def parse_kda(text: str) -> tuple[int, int, int] | None:
    """解析 K/D/A 数字。"""
    m = re.search(r"(\d{1,2})\s*[/\\|]\s*(\d{1,2})\s*[/\\|]\s*(\d{1,2})", text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def parse_gold(text: str) -> int | None:
    """解析当前金钱数字。"""
    digits = re.findall(r"\d+", text.replace(",", ""))
    if not digits:
        return None
    return int("".join(digits))


class OcrReader:
    """懒加载 RapidOCR 引擎，未安装时优雅降级返回空字符串。"""

    def __init__(self) -> None:
        self._engine: Any = None
        self._attempted = False

    def _ensure_engine(self) -> Any:
        if self._attempted:
            return self._engine
        self._attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        except ImportError:
            self._engine = None
        return self._engine

    def read_text(self, image: Any) -> str:
        engine = self._ensure_engine()
        if engine is None or image is None:
            return ""
        result, _ = engine(image)
        if not result:
            return ""
        return " ".join(item[1] for item in result if len(item) >= 2)
