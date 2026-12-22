"""小地图圆形头像 → 英雄名 模板匹配（纯 OpenCV/numpy，零模型权重）。

模板来源：`tools/fetch_hero_icons.py` 从《梦三国 2》官网拉取的全量英雄头像
（`hero_icons/<HERO_ID>.jpg` + `hero_icons.json` 名称映射）。

匹配思路：
- 小地图英雄头像就是官网方形头像裁剪成的圆形，直径约 21px（2560x1440 窗口）；
- 取圆环中心附近的小方块，缩放到 36x36，只保留圆形区域像素，做零均值单位化；
- 对 135 个英雄模板做向量点积（等价皮尔逊相关），并在 ±2px 范围内做小步平移搜索，
  取最高分；分数与次高英雄拉开明显差距才采纳，否则回退为"对面N号"。
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

ICON_DIR = Path(__file__).resolve().parent / "hero_icons"
MANIFEST_PATH = Path(__file__).resolve().parent / "hero_icons.json"

TEMPLATE_SIZE = 36
MASK_FRACTION = 0.45
CROP_RADIUS = 11.5          # 参考分辨率(342px 宽小地图)下取头像的方块半径
SHIFT_RANGE = 2.0           # 环中心与头像中心的偏差搜索范围（像素，参考分辨率）
SHIFT_STEP = 0.5
MATCH_THRESHOLD = 0.55      # 最低相关分数
MATCH_MARGIN = 0.06         # 与次高英雄的最小分差


@functools.lru_cache(maxsize=4)
def _disk_indices(size: int = TEMPLATE_SIZE, mask_fraction: float = MASK_FRACTION) -> Any:
    import numpy as np

    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    disk = ((xx - c) ** 2 + (yy - c) ** 2) <= (size * mask_fraction) ** 2
    return disk


def _feature(img_bgr: Any, size: int = TEMPLATE_SIZE) -> Any:
    """方形裁剪图 → 圆形区域零均值单位向量。"""
    import cv2
    import numpy as np

    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    v = resized[_disk_indices(size)].reshape(-1)
    v = v - v.mean()
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-6 else v


def _crop_disk(src: Any, cx: float, cy: float, rad: float) -> Any:
    """从源图裁出以 (cx, cy) 为中心、边长 2*rad 的方块，越界部分按边缘复制。"""
    import cv2
    import numpy as np

    x0 = int(round(cx - rad))
    y0 = int(round(cy - rad))
    side = max(2, int(round(rad * 2)))
    h, w = src.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - w, y0 + side - h) + 2
    padded = cv2.copyMakeBorder(src, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return padded[y0 + pad : y0 + pad + side, x0 + pad : x0 + pad + side]


class HeroMatcher:
    """加载官网英雄头像库并对外提供头像裁剪打分。"""

    def __init__(self, icon_dir: Path = ICON_DIR, manifest_path: Path = MANIFEST_PATH) -> None:
        self.icon_dir = Path(icon_dir)
        self.manifest_path = Path(manifest_path)
        self.names: list[str] = []
        self._matrix: Any = None
        self._load()

    @property
    def available(self) -> bool:
        return self._matrix is not None and len(self.names) > 0

    def _load(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError:
            return
        if not self.manifest_path.exists():
            return
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        feats: list[Any] = []
        names: list[str] = []
        for hero in manifest.get("heroes", []):
            name = str(hero.get("name") or "").strip()
            path = self.icon_dir / f"{hero.get('id')}.jpg"
            if not name or not path.exists():
                continue
            img = cv2.imread(str(path))
            if img is None or img.size == 0:
                continue
            feats.append(_feature(img))
            names.append(name)
        if feats:
            self._matrix = np.stack(feats).astype(np.float32)
            self.names = names

    def match_crop(self, crop_bgr: Any) -> tuple[str, float, float] | None:
        """直接对一张方形头像裁剪图打分，返回 (英雄名, 最高分, 次高分差)。"""
        if not self.available or crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
            return None
        import numpy as np

        v = _feature(crop_bgr)
        per_name = self._scores_by_name(np.asarray(self._matrix @ v))
        names = sorted(per_name, key=lambda n: per_name[n], reverse=True)
        best = names[0]
        second = names[1] if len(names) > 1 else best
        return best, float(per_name[best]), float(per_name[best] - per_name[second])

    def match_avatar(
        self,
        minimap_crop: Any,
        cx: float,
        cy: float,
        scale: float = 1.0,
        accept: bool = True,
    ) -> tuple[str, float, float] | None:
        """在小地图裁剪图上，围绕环中心 (cx, cy) 做小步平移搜索后匹配英雄名。

        两段式搜索：先 1px 步长粗搜，再在最佳位置附近 0.5px 细搜。
        accept=True 时分数或差距不足直接返回 None（回退成"对面N号"）。
        """
        if not self.available or minimap_crop is None:
            return None
        import numpy as np

        rad = CROP_RADIUS * scale

        def score_shifts(shifts: list[tuple[float, float]]) -> Any:
            vecs = []
            for dx, dy in shifts:
                crop = _crop_disk(minimap_crop, cx + dx * scale, cy + dy * scale, rad)
                vecs.append(_feature(crop))
            batch = np.stack(vecs).astype(np.float32)
            return batch @ self._matrix.T  # (平移数, 英雄数)

        coarse = np.arange(-SHIFT_RANGE, SHIFT_RANGE + 1e-6, 1.0)
        coarse_shifts = [(float(dx), float(dy)) for dy in coarse for dx in coarse]
        coarse_scores = score_shifts(coarse_shifts)
        best_flat = int(np.argmax(coarse_scores.max(axis=1)))
        best_dx, best_dy = coarse_shifts[best_flat]

        fine_shifts = [
            (best_dx + ddx, best_dy + ddy)
            for ddy in (-SHIFT_STEP, 0.0, SHIFT_STEP)
            for ddx in (-SHIFT_STEP, 0.0, SHIFT_STEP)
            if not (ddx == 0.0 and ddy == 0.0)
        ]
        all_scores = np.concatenate([coarse_scores, score_shifts(fine_shifts)], axis=0)
        per_name = self._scores_by_name(all_scores.max(axis=0))
        names = sorted(per_name, key=lambda n: per_name[n], reverse=True)
        best = names[0]
        second = names[1] if len(names) > 1 else best
        best_score = float(per_name[best])
        margin = best_score - float(per_name[second])
        if accept and (best_score < MATCH_THRESHOLD or margin < MATCH_MARGIN):
            return None
        return best, best_score, margin

    def _scores_by_name(self, scores: Any) -> dict[str, float]:
        """同一英雄多张模板时取最高分，按英雄名聚合。"""
        per_name: dict[str, float] = {}
        for name, sc in zip(self.names, scores.tolist()):
            if name not in per_name or sc > per_name[name]:
                per_name[name] = float(sc)
        return per_name


@functools.lru_cache(maxsize=1)
def get_matcher() -> HeroMatcher:
    return HeroMatcher()
