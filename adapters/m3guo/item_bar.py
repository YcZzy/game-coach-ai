"""底部 6 格装备栏自动识别模块（零重依赖骨架 + 可选 OpenCV 模板匹配）。

设计原则：
- 核心导入保持纯 Python 标准库；`cv2` / `numpy` 仅在真实抓图检测函数内懒加载；
- 当 `adapters/m3guo/item_icons/` 尚无装备图标模板时优雅跳过，不影响主流程；
- 内置轻量像素签名缓存，装备栏画面未变化时直接跳过匹配（0 CPU 浪费）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ITEM_ICON_DIR = Path(__file__).resolve().parent / "item_icons"
ITEM_MANIFEST_PATH = Path(__file__).resolve().parent / "item_icons.json"


def slot_regions_from_bar(
    bar_region: dict[str, float],
    slots: int = 6,
    cols: int = 3,
) -> list[dict[str, float]]:
    """把 6 格装备栏（默认 3 列 × 2 行）切分为归一化子框。"""
    n_slots = max(1, int(slots))
    n_cols = max(1, int(cols))
    n_rows = max(1, (n_slots + n_cols - 1) // n_cols)
    bx = float(bar_region.get("x", 0.0))
    by = float(bar_region.get("y", 0.0))
    bw = float(bar_region.get("w", 0.0))
    bh = float(bar_region.get("h", 0.0))
    cw = bw / n_cols
    ch = bh / n_rows
    regions: list[dict[str, float]] = []
    for i in range(n_slots):
        r, c = divmod(i, n_cols)
        regions.append(
            {
                "x": round(bx + c * cw, 5),
                "y": round(by + r * ch, 5),
                "w": round(cw, 5),
                "h": round(ch, 5),
            }
        )
    return regions


def parse_item_ocr_names(text: str, known_items: set[str] | None = None) -> list[str]:
    """从悬停/装备栏 OCR 文本中提取已购大件名（纯标准库）。"""
    clean = str(text or "").replace(" ", "").replace("＊", "*")
    if not clean:
        return []
    found: list[str] = []
    pool = known_items
    if pool is None:
        try:
            from adapters.m3guo import ai_kb

            kb = ai_kb.load_ai_kb()
            pool = set((kb.get("items") or {}).keys())
        except Exception:
            pool = set()
    for name in pool:
        if len(name) >= 2 and name in clean and name not in found:
            found.append(name)
        elif "*" in name:
            short = name.split("*")[-1]
            if len(short) >= 2 and short in clean and name not in found:
                found.append(name)
    return found


class ItemBarTracker:
    """基于签名缓存 + 可选模板匹配的 6 格装备栏追踪器。"""

    def __init__(
        self,
        icon_dir: Path = ITEM_ICON_DIR,
        manifest_path: Path = ITEM_MANIFEST_PATH,
        accept_score: float = 0.78,
    ) -> None:
        self.icon_dir = Path(icon_dir)
        self.manifest_path = Path(manifest_path)
        self.accept_score = float(accept_score)
        self._last_sig: bytes | None = None
        self._last_items: list[str] = []
        self._templates: list[tuple[str, Any]] | None = None

    def reset(self) -> None:
        self._last_sig = None
        self._last_items = []

    def _load_templates(self) -> list[tuple[str, Any]]:
        if self._templates is not None:
            return self._templates
        self._templates = []
        if not self.icon_dir.exists() or not self.manifest_path.exists():
            return self._templates
        try:
            import cv2
        except ImportError:
            return self._templates
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return self._templates
        for entry in manifest.get("items") or []:
            name = str(entry.get("name") or "").strip()
            file_name = str(entry.get("file") or "").strip()
            path = self.icon_dir / file_name
            if not name or not file_name or not path.exists():
                continue
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                self._templates.append((name, cv2.resize(img, (32, 32))))
        return self._templates

    @property
    def has_templates(self) -> bool:
        return bool(self._load_templates())

    def detect(self, frame: Any, bar_region: dict[str, float]) -> list[str]:
        """检测装备栏中已购大件名；无模板/无 OpenCV 时返回空列表。"""
        if frame is None or not bar_region:
            return []
        templates = self._load_templates()
        if not templates:
            return []
        try:
            import cv2
            import numpy as np

            from adapters.m3guo.capture import crop_region
        except ImportError:
            return []
        bar_crop = crop_region(frame, bar_region)
        if bar_crop is None or getattr(bar_crop, "size", 0) == 0:
            return []
        sig = bar_crop[::6, ::6].tobytes()
        if sig == self._last_sig:
            return list(self._last_items)
        self._last_sig = sig

        detected: list[str] = []
        for slot in slot_regions_from_bar(bar_region):
            crop = crop_region(frame, slot)
            if crop is None or getattr(crop, "size", 0) == 0:
                continue
            resized = cv2.resize(crop, (32, 32))
            if float(np.mean(resized)) < 18.0:
                continue
            best_name = ""
            best_score = self.accept_score
            for name, tpl in templates:
                res = cv2.matchTemplate(resized, tpl, cv2.TM_CCOEFF_NORMED)
                score = float(res[0][0])
                if score >= best_score:
                    best_score = score
                    best_name = name
            if best_name and best_name not in detected:
                detected.append(best_name)
        self._last_items = detected
        return list(detected)
