"""选英雄界面识别：头像亮/暗判定 + 可选英雄识别 + 双方禁用/阵容识别。

界面依据（2560x1440 窗口实测，梦三国2 娱乐三国无双房间选人阶段）：
- 右侧全英雄网格：9 列（分 3 组，每组 3 列）× 10 行；亮着的头像=当前可选，暗色=已被选/禁用，锁=未解锁；
- 左侧「禁用英雄」面板：我方/敌方 各 4 格（67px 方框，行距 79px）；
- 下方阵容槽：我方 5 格（顶部、带玩家昵称，右侧标注阵营名）与 敌方 5 格（底部、标注“玩家”）。

识别方式：
- 亮度（HSV V 通道均值）+ 饱和度判断格子是「亮（可选）」「暗（不可选）」「锁（灰色挂锁）」；
- 对亮格/槽位头像做多尺度模板匹配（144 张官网头像模板）：
  粗筛 = 颜色布局 + 边缘走向 两个向量点积；细比 = 颜色图与边缘图分别在打码后做归一化互相关，
  两路得分相加；最后按“每个英雄只能出现一次”做全局贪心分配，冲突时由高分格优先占用；
- 逐格缩略图缓存：只有变化的格子才重新匹配，选人阶段每次更新耗时 < 1 秒。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any

ICON_DIR = Path(__file__).resolve().parent / "hero_icons"
MANIFEST_PATH = Path(__file__).resolve().parent / "hero_icons.json"
KNOWLEDGE_PATH = Path(__file__).resolve().parent / "heroes_knowledge.json"

# ---- 几何布局（基于 2560x1440 游戏窗口，运行时按实际帧尺寸缩放）----
BASE_W, BASE_H = 2560.0, 1440.0

# 英雄网格：每组 3 列的左右边界，共 3 组 9 列
GRID_GROUPS = (
    (1466.0, 1542.0, 1618.0, 1694.0),
    (1716.0, 1793.0, 1870.0, 1947.0),
    (1969.0, 2046.0, 2123.0, 2200.0),
)
GRID_ROW_TOP0 = 105.0
GRID_ROW_PITCH = 81.2
GRID_ROWS = 10

# 禁用槽：我方在上一行、敌方在下一行，每行 4 格
BAN_SLOT_X = (171.0, 250.0, 329.0, 408.0)
BAN_SLOT_Y = {"ally": 568.0, "enemy": 647.0}
BAN_SLOT_SIZE = 67.0

# 阵容槽：我方（上方 5 格）与 敌方（下方 5 格），槽中心坐标
LINEUP_CENTER_X = {"ally": 1580.0, "enemy": 1906.0}
LINEUP_DX = 80.0
LINEUP_CENTER_Y = {"ally": 1075.0, "enemy": 1347.0}
LINEUP_HALF = 31.0

# 亮度/饱和度阈值（HSV，0..255）
BRIGHT_V_MIN = 30.0      # 格内平均 V ≥ 该值：头像亮着（可选或挂锁）
LOCK_V_MAX = 60.0        # 亮格里低饱和 + 中低亮度 → 视为“灰色挂锁”而非英雄
LOCK_S_MAX = 62.0
SLOT_OCCUPIED_V_MIN = 30.0

# 匹配参数
MATCH_SIZE = 48          # 粗筛特征分辨率
COARSE_FRACS = (0.74, 0.84, 0.94)
COARSE_SHIFTS = (-2.5, 0.0, 2.5)
FINE_SCALES = (74, 82, 90, 98)   # 细比模板占放大后格子的百分比
FINE_UPSCALE = 1.5
SHORTLIST_PER_FEATURE = 3        # 粗筛每路特征保留候选数
GRID_ACCEPT_SCORE = 1.0          # 网格格“认出来”的最低融合分（颜色NCC+边缘NCC）
SLOT_ACCEPT_SCORE = 1.25         # 禁用/阵容槽（图标更清晰）最低融合分
SLOT_ACCEPT_MARGIN = 0.08
CACHE_THUMB = 12
CACHE_DIFF_THRESHOLD = 3.0


def compute_layout_transform(w: int, h: int) -> tuple[float, float, float, float]:
    """计算等比居中 letterbox 映射 (sx, sy, ox, oy)，适配 16:10 / 21:9 等非 16:9 画面。"""
    wf, hf = float(max(1, w)), float(max(1, h))
    base_aspect = BASE_W / BASE_H
    cur_aspect = wf / hf
    if abs(cur_aspect - base_aspect) <= 0.05:
        return wf / BASE_W, hf / BASE_H, 0.0, 0.0
    # 偏宽（21:9）：按高度等比居中；偏高（16:10）：按宽度等比居中
    if cur_aspect > base_aspect:
        scale = hf / BASE_H
        ox = (wf - BASE_W * scale) * 0.5
        return scale, scale, ox, 0.0
    scale = wf / BASE_W
    oy = (hf - BASE_H * scale) * 0.5
    return scale, scale, 0.0, oy


def _norm_name(name: str) -> str:
    return (name or "").replace("＊", "*").replace(" ", "").strip()


class _SquareIconMatcher:
    """方形英雄头像多尺度模板匹配器（颜色 + 边缘 双路打分）。"""

    def __init__(self, icon_dir: Path = ICON_DIR, manifest_path: Path = MANIFEST_PATH) -> None:
        self.names: list[str] = []
        self._mask: Any = None
        self._mask_img: Any = None
        self._coarse_c: Any = None
        self._coarse_e: Any = None
        self._tex: list[Any] = []      # 模板原图（彩色）
        self._te: list[Any] = []       # 模板边缘图
        self._load(Path(icon_dir), Path(manifest_path))

    @property
    def available(self) -> bool:
        return self._coarse_c is not None

    def _load(self, icon_dir: Path, manifest_path: Path) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError:
            return
        if not manifest_path.exists():
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        size = MATCH_SIZE
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        c0 = (size - 1) / 2.0
        disk = ((xx - c0) ** 2 + (yy - c0) ** 2) <= (size * 0.44) ** 2
        # 屏蔽右上角（“增强”角标）与右下角（梦字角标/绿色边框）区域，只比对头像主体
        mask = disk & ~((xx > size * 0.58) & (yy < size * 0.42)) & ~((xx > size * 0.66) & (yy > size * 0.66))
        self._mask = mask
        self._mask_img = (mask.astype(np.uint8) * 255)
        coarse_c: list[Any] = []
        coarse_e: list[Any] = []
        tex: list[Any] = []
        te: list[Any] = []
        names: list[str] = []
        for hero in manifest.get("heroes", []):
            name = _norm_name(str(hero.get("name") or ""))
            path = icon_dir / f"{hero.get('id')}.jpg"
            if not name or not path.exists():
                continue
            img = cv2.imread(str(path))
            if img is None or img.size == 0:
                continue
            c_vec, e_vec = self._vectors(img)
            if c_vec is None:
                continue
            coarse_c.append(c_vec)
            coarse_e.append(e_vec)
            tex.append(img)
            te.append(self._edge_map(img))
            names.append(name)
        if not coarse_c:
            return
        self.names = names
        self._coarse_c = np.stack(coarse_c).astype(np.float32)
        self._coarse_e = np.stack(coarse_e).astype(np.float32)
        self._tex = tex
        self._te = te

    @staticmethod
    def _edge_map(bgr: Any) -> Any:
        import cv2
        import numpy as np

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = cv2.GaussianBlur(gray, (0, 0), 1.2)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 1.0)

    def _vectors(self, img_bgr: Any) -> tuple[Any, Any]:
        """返回 (颜色布局向量, 边缘走向向量)，均为 mask 像素上的零均值单位向量。"""
        import cv2
        import numpy as np

        size = MATCH_SIZE
        res = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        c = res[self._mask].reshape(-1).astype(np.float32)
        c = c - float(c.mean())
        n = float(np.linalg.norm(c))
        if n > 1e-6:
            c = c / n
        em = self._edge_map(img_bgr)
        e = cv2.resize(em, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)[self._mask].reshape(-1).astype(np.float32)
        e = e - float(e.mean())
        n = float(np.linalg.norm(e))
        if n > 1e-6:
            e = e / n
        return c, e

    def match_top(self, crop_bgr: Any, topk: int = 4) -> list[tuple[str, float]]:
        """返回 [(英雄名, 融合分)] 降序；模板不可用/裁剪无效时返回 []。"""
        if not self.available or crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
            return []
        try:
            import cv2
            import numpy as np
        except ImportError:
            return []
        h, w = crop_bgr.shape[:2]
        if min(h, w) < 12:
            return []
        # ---- 粗筛：多尺度/平移取子块，算颜色与边缘向量并点积全部模板 ----
        rows_c: list[Any] = []
        rows_e: list[Any] = []
        for frac in COARSE_FRACS:
            side = int(round(min(h, w) * frac))
            if side < 10:
                continue
            for dy in COARSE_SHIFTS:
                for dx in COARSE_SHIFTS:
                    x0 = int(round(w / 2.0 + dx - side / 2.0))
                    y0 = int(round(h / 2.0 + dy - side / 2.0))
                    if x0 < 0 or y0 < 0 or x0 + side > w or y0 + side > h:
                        continue
                    c, e = self._vectors(crop_bgr[y0 : y0 + side, x0 : x0 + side])
                    rows_c.append(c)
                    rows_e.append(e)
        if not rows_c:
            return []
        # 逐行点积（避免 OpenBLAS 多线程在极小矩阵上的线程抖动）
        size_sc = len(self.names)
        sc_c = np.full(size_sc, -1.0, dtype=np.float32)
        sc_e = np.full(size_sc, -1.0, dtype=np.float32)
        for a in rows_c:
            np.maximum(sc_c, self._coarse_c @ a, out=sc_c)
        for b in rows_e:
            np.maximum(sc_e, self._coarse_e @ b, out=sc_e)
        sc_sum = sc_c + sc_e
        k = min(SHORTLIST_PER_FEATURE, len(self.names))
        idx = set(np.argsort(-sc_c)[:k].tolist())
        idx |= set(np.argsort(-sc_e)[:k].tolist())
        idx |= set(np.argsort(-sc_sum)[:k].tolist())

        # ---- 细比：放大裁剪图，对候选模板在多个尺度上做打码归一化互相关 ----
        big = cv2.resize(
            crop_bgr,
            (int(round(w * FINE_UPSCALE)), int(round(h * FINE_UPSCALE))),
            interpolation=cv2.INTER_CUBIC,
        )
        be = self._edge_map(big)
        bh, bw = big.shape[:2]
        fine: dict[int, float] = {}
        for i in idx:
            best_c = -1.0
            best_e = -1.0
            for pct in FINE_SCALES:
                side = int(round(min(bh, bw) * pct / 100.0))
                if side < 12 or side >= min(bh, bw) + 1:
                    continue
                mm = cv2.resize(self._mask_img, (side, side), interpolation=cv2.INTER_NEAREST)
                tt = cv2.resize(self._tex[i], (side, side), interpolation=cv2.INTER_AREA)
                v = float(np.nanmax(cv2.matchTemplate(big, tt, cv2.TM_CCOEFF_NORMED, mask=mm)))
                if v > best_c:
                    best_c = v
                tep = cv2.resize(self._te[i], (side, side), interpolation=cv2.INTER_AREA)
                ve = float(np.nanmax(cv2.matchTemplate(be, tep, cv2.TM_CCOEFF_NORMED, mask=mm)))
                if ve > best_e:
                    best_e = ve
            fine[int(i)] = best_c + best_e
        ranked = sorted(fine.items(), key=lambda kv: -kv[1])[:topk]
        return [(self.names[i], float(s)) for i, s in ranked]


def _is_confident(score: float, margin: float, *, score_min: float, margin_min: float) -> bool:
    return score >= score_min and margin >= margin_min


@dataclass
class HeroSelectState:
    """选人界面一次扫描的结果快照。"""

    available: list[str] = field(default_factory=list)        # 亮着且识别出名字的可选英雄
    unknown_bright: int = 0                                    # 亮着但没认出的格子数
    bans_ally: list[str] = field(default_factory=list)
    bans_enemy: list[str] = field(default_factory=list)
    picks_ally: list[str] = field(default_factory=list)        # 长度 5，空位为 ""
    picks_enemy: list[str] = field(default_factory=list)
    locked_slots: int = 0                                      # 灰色挂锁格数
    ts: float = 0.0
    signature: Any = None

    @property
    def picked_ally(self) -> list[str]:
        return [p for p in self.picks_ally if p]

    @property
    def picked_enemy(self) -> list[str]:
        return [p for p in self.picks_enemy if p]

    def change_key(self) -> tuple:
        """判断“禁用/选人结果是否变化”的键（不含可选池，避免重复播报）。"""
        return (
            tuple(self.bans_ally),
            tuple(self.bans_enemy),
            tuple(self.picks_ally),
            tuple(self.picks_enemy),
        )

    def summary_line(self) -> str:
        def _j(xs: list[str]) -> str:
            return "/".join(xs) if xs else "无"

        return (
            f"可选英雄 {len(self.available)} 个；"
            f"我方禁用 {_j(self.bans_ally)}；敌方禁用 {_j(self.bans_enemy)}；"
            f"我方已选 {_j(self.picked_ally)}；敌方已选 {_j(self.picked_enemy)}"
            f"（亮格未识别 {self.unknown_bright}，挂锁 {self.locked_slots}）"
        )

    def state_summary(self) -> str:
        """给语音问答 / LLM 推荐用的自然语言状态摘要。"""
        def _j(xs: list[str]) -> str:
            return "、".join(xs) if xs else "无"

        avail = "、".join(self.available) if self.available else "（尚未识别到）"
        lines = [
            "当前界面：选择英雄界面（选人阶段，对局尚未开始）",
            f"我方已选英雄：{_j(self.picked_ally)}（{len(self.picked_ally)}/5）",
            f"敌方已选英雄：{_j(self.picked_enemy)}（{len(self.picked_enemy)}/5）",
            f"我方禁用：{_j(self.bans_ally)}；敌方禁用：{_j(self.bans_enemy)}",
            f"当前头像亮着、可以选择的英雄：{avail}",
        ]
        try:
            from adapters.m3guo import ai_kb

            roles_txt = ai_kb.draft_roles_text(self.available)
            hot_names = [r.get("name") for r in ai_kb.hot_list()[:5] if r.get("name")]
            if roles_txt:
                lines.append(f"可选英雄定位与热度（官方AI资料库，热=热度榜名次）：{roles_txt}")
            if hot_names:
                lines.append(f"当前版本热度榜前五：{'、'.join(hot_names)}")
        except Exception:
            pass
        lines += [
            "选人建议要求：先判断我方阵容缺哪个位置（优势路/中路/劣势路/打野/辅助游走），"
            "再结合敌方已选英雄与禁用情况、官方资料库定位与热度给出建议；只能从“头像亮着、可以选择”的英雄名单里推荐，"
            "绝对不要推荐名单之外、已暗掉、被禁用或被选的英雄。",
        ]
        return "；".join(lines)


def build_local_draft_advice(state: HeroSelectState, knowledge: dict[str, Any] | None = None) -> str:
    """无 LLM 时的本地兜底选人建议：结合官方资料库定位/热度/克制，只从可选名单里挑。"""
    if not state.available:
        return "选人阶段，等我认全头像再给你推荐。"
    try:
        from adapters.m3guo import ai_kb

        if ai_kb.has_data():
            line, _picks = ai_kb.draft_pick_line(state.available, state.picked_ally, state.picked_enemy)
            if line:
                return line
    except Exception:
        pass
    # 资料库不可用时回退旧逻辑
    roles = ("优势路", "中路", "劣势路", "打野", "辅助游走")
    missing = roles[len(state.picked_ally)] if len(state.picked_ally) < len(roles) else "团战"
    pick = state.available[0]
    kb_heroes: list[str] = []
    if knowledge:
        kb_heroes = [_norm_name(str(h.get("name") or "")) for h in knowledge.get("heroes", [])]
    hot = [n for n in state.available if n in kb_heroes]
    if hot:
        pick = hot[0]
    enemy_txt = f"，对面有{'、'.join(state.picked_enemy)}" if state.picked_enemy else ""
    return f"我们缺{missing}，头像亮着的里面{pick}不错{enemy_txt}，可以选它！"


def knowledge_hints(state: HeroSelectState, knowledge: dict[str, Any] | None = None, max_items: int = 10) -> str:
    """挑出与当前选人相关的攻略要点：官方资料库定位/热度/推荐出装 + 热门英雄要点。"""
    if knowledge is None:
        try:
            knowledge = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
        except Exception:
            knowledge = {}
    tips: list[str] = []
    seen: set[str] = set()
    # 1) 官方 AI 资料库：双方已选/禁用 + 可选池里的定位、热度、推荐出装
    try:
        from adapters.m3guo import ai_kb

        ordered = list(state.picked_ally) + list(state.picked_enemy) + list(state.available)
        for raw in ordered:
            name = _norm_name(str(raw or ""))
            if not name or name in seen:
                continue
            brief = ai_kb.hero_brief(name)
            if brief:
                seen.add(name)
                tips.append(brief)
            if len(tips) >= max_items:
                break
    except Exception:
        pass
    # 2) 本地热门英雄要点补充
    focus = set(state.available) | set(state.picked_ally) | set(state.picked_enemy)
    focus |= set(state.bans_ally) | set(state.bans_enemy)
    for h in knowledge.get("heroes", []):
        if len(tips) >= max_items + 4:
            break
        name = _norm_name(str(h.get("name") or ""))
        if name in focus and name not in seen:
            tip = str(h.get("tip") or "").strip()
            kw = str(h.get("keywords") or "").strip()
            if tip:
                seen.add(name)
                tips.append(f"{name}（{kw}）：{tip}")
    return " | ".join(tips)


class HeroSelectAnalyzer:
    """对选人界面整帧做分析：网格可选池 + 双方禁用 + 双方阵容（带逐格缓存）。"""

    def __init__(self, icon_dir: Path = ICON_DIR, manifest_path: Path = MANIFEST_PATH) -> None:
        self._matcher: _SquareIconMatcher | None = None
        self._icon_dir = Path(icon_dir)
        self._manifest_path = Path(manifest_path)
        self._knowledge: dict[str, Any] | None = None
        self._cache: dict[tuple, tuple[Any, Any]] = {}   # key -> (缩略图, 识别结果)
        self._last_cell_recomputed = 0
        self._last_analyze_sec = 0.0

    def _get_matcher(self) -> _SquareIconMatcher:
        if self._matcher is None:
            self._matcher = _SquareIconMatcher(self._icon_dir, self._manifest_path)
        return self._matcher

    def knowledge(self) -> dict[str, Any]:
        if self._knowledge is None:
            try:
                self._knowledge = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
            except Exception:
                self._knowledge = {}
        return self._knowledge

    def reset_cache(self) -> None:
        """清空逐格缓存（离开选人界面 / 新一局选人时调用）。"""
        self._cache.clear()

    # ---- 几何换算 ----
    def _scale(self, frame: Any) -> tuple[float, float]:
        h, w = frame.shape[:2]
        return w / BASE_W, h / BASE_H

    def _grid_cells(self, sx: float, sy: float) -> list[tuple[tuple[int, int], float, float, float, float]]:
        """[(key, x1, y1, x2, y2)]，9 列 × 10 行。"""
        cells: list[tuple[tuple[int, int], float, float, float, float]] = []
        col = 0
        for group in GRID_GROUPS:
            for i in range(3):
                x1, x2 = group[i] * sx, group[i + 1] * sx
                cw = x2 - x1
                side = min(cw - 12.0 * sx, GRID_ROW_PITCH * sy - 14.0 * sy)
                cx = (x1 + x2) / 2.0
                for r in range(GRID_ROWS):
                    y1 = (GRID_ROW_TOP0 + GRID_ROW_PITCH * r) * sy
                    y2 = (GRID_ROW_TOP0 + GRID_ROW_PITCH * (r + 1)) * sy
                    cy = (y1 + y2) / 2.0
                    cells.append((("grid", col, r), cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0))
                col += 1
        return cells

    def _ban_boxes(self, sx: float, sy: float) -> list[tuple[tuple, float, float, float, float]]:
        boxes = []
        size = BAN_SLOT_SIZE
        for side in ("ally", "enemy"):
            y = BAN_SLOT_Y[side] * sy
            for i, x in enumerate(BAN_SLOT_X):
                boxes.append((("ban", side, i), x * sx, y, (x + size) * sx, (y + size) * sy))
        return boxes

    def _lineup_boxes(self, sx: float, sy: float) -> list[tuple[tuple, float, float, float, float]]:
        boxes = []
        half = LINEUP_HALF
        for side in ("ally", "enemy"):
            cy = LINEUP_CENTER_Y[side] * sy
            cx0 = LINEUP_CENTER_X[side] * sx
            for i in range(5):
                cx = cx0 + LINEUP_DX * i * sx
                boxes.append((("lineup", side, i), cx - half, cy - half, cx + half, cy + half))
        return boxes

    @staticmethod
    def _crop(frame: Any, x1: float, y1: float, x2: float, y2: float) -> Any:
        h, w = frame.shape[:2]
        ix1 = max(0, int(round(x1)))
        iy1 = max(0, int(round(y1)))
        ix2 = min(w, int(round(x2)))
        iy2 = min(h, int(round(y2)))
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            return None
        return frame[iy1:iy2, ix1:ix2]

    @staticmethod
    def _stats_and_thumb(crop: Any) -> tuple[float, float, Any]:
        import cv2

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        mean_s = float(hsv[:, :, 1].mean())
        small = cv2.resize(crop, (CACHE_THUMB, CACHE_THUMB), interpolation=cv2.INTER_AREA)
        thumb = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype("float32").reshape(-1)
        return mean_v, mean_s, thumb

    @staticmethod
    def _thumb_same(old_thumb: Any, new_thumb: Any) -> bool:
        try:
            import numpy as np

            if old_thumb is None or old_thumb.shape != new_thumb.shape:
                return False
            return float(np.abs(old_thumb - new_thumb).mean()) <= CACHE_DIFF_THRESHOLD
        except Exception:
            return False

    # ---- 变化检测签名（缩略图拼接，供外部判断界面是否有变化）----
    def signature(self, frame: Any) -> Any:
        import numpy as np

        sx, sy = self._scale(frame)
        thumbs: list[Any] = []
        all_boxes = (
            [(k, *x) for k, *x in self._grid_cells(sx, sy)]
            + list(self._ban_boxes(sx, sy))
            + list(self._lineup_boxes(sx, sy))
        )
        for _key, x1, y1, x2, y2 in all_boxes:
            crop = self._crop(frame, x1, y1, x2, y2)
            if crop is None:
                thumbs.append(np.zeros(CACHE_THUMB * CACHE_THUMB, dtype=np.float32))
                continue
            _mv, _ms, thumb = self._stats_and_thumb(crop)
            thumbs.append(thumb)
        return np.concatenate(thumbs)

    @staticmethod
    def is_changed(old_sig: Any, new_sig: Any, threshold: float = 2.0) -> bool:
        if old_sig is None or new_sig is None:
            return True
        try:
            import numpy as np

            if getattr(old_sig, "shape", None) != getattr(new_sig, "shape", None):
                return True
            return float(np.abs(old_sig - new_sig).mean()) > threshold
        except Exception:
            return True

    # ---- 单格识别（带缓存）----
    def _cell_payload(self, key: tuple, crop: Any) -> Any:
        """返回该格子的识别结果；缩略图没变则直接复用缓存。"""
        mean_v, mean_s, thumb = self._stats_and_thumb(crop)
        cached = self._cache.get(key)
        if cached is not None and self._thumb_same(cached[0], thumb):
            return cached[1]
        matcher = self._get_matcher()
        kind = key[0]
        if kind == "grid":
            if mean_v < BRIGHT_V_MIN:
                payload: Any = ("dim", [])
            elif mean_v < LOCK_V_MAX and mean_s < LOCK_S_MAX:
                payload = ("lock", [])
            else:
                payload = ("bright", matcher.match_top(crop, topk=4))
        else:
            if mean_v < SLOT_OCCUPIED_V_MIN:
                payload = ("empty", [])
            else:
                payload = ("slot", matcher.match_top(crop, topk=3))
        self._cache[key] = (thumb, payload)
        self._last_cell_recomputed += 1
        return payload

    def analyze(self, frame: Any, precomputed_sig: Any = None) -> HeroSelectState:
        import numpy as np

        t0 = time.time()
        h, w = frame.shape[:2]
        sx, sy, ox, oy = compute_layout_transform(w, h)
        if (ox != 0.0 or oy != 0.0) and not getattr(self, "_aspect_warned", False):
            self._aspect_warned = True
            print(
                f"[DRAFT] 检测到非 16:9 画面 {w}x{h}，已启用等比居中坐标映射（偏移 {ox:.0f},{oy:.0f}px）。",
            )
        self._last_cell_recomputed = 0
        state = HeroSelectState(ts=time.time())
        sig_parts: list[Any] = []
        collect_sig = precomputed_sig is None

        # 1) 网格：收集每个亮格的前几名候选，随后做“英雄不重复”的全局贪心分配
        grid_cands: list[tuple[tuple[int, int], list[tuple[str, float]]]] = []
        unknown_bright = 0
        locked = 0
        for key, x1, y1, x2, y2 in self._grid_cells(sx, sy):
            crop = self._crop(frame, x1 + ox, y1 + oy, x2 + ox, y2 + oy)
            if crop is None:
                if collect_sig:
                    sig_parts.append(np.zeros(CACHE_THUMB * CACHE_THUMB, dtype=np.float32))
                continue
            kind, cands = self._cell_payload(key, crop)
            if collect_sig:
                cached = self._cache.get(key)
                sig_parts.append(cached[0] if cached is not None else np.zeros(CACHE_THUMB * CACHE_THUMB, dtype=np.float32))
            if kind == "dim":
                continue
            if kind == "lock":
                locked += 1
                continue
            if not cands:
                unknown_bright += 1
                continue
            grid_cands.append((key[1:], cands))

        # 贪心分配：所有 (分数, 格子, 英雄) 按分数降序，格子与英雄都只能被占用一次
        pairs: list[tuple[float, tuple[int, int], str]] = []
        for cell_key, cands in grid_cands:
            for name, score in cands:
                if score >= GRID_ACCEPT_SCORE:
                    pairs.append((score, cell_key, name))
        pairs.sort(key=lambda x: -x[0])
        assigned: dict[tuple[int, int], str] = {}
        used_heroes: set[str] = set()
        for score, cell_key, name in pairs:
            if cell_key in assigned or name in used_heroes:
                continue
            assigned[cell_key] = name
            used_heroes.add(name)
        # 按网格顺序输出可选池
        ordered: list[str] = []
        for cell_key, _cands in grid_cands:
            if cell_key in assigned:
                ordered.append(assigned[cell_key])
        state.available = ordered
        state.unknown_bright = unknown_bright + sum(1 for k, _ in grid_cands if k not in assigned)
        state.locked_slots = locked

        # 2) 禁用槽（我方/敌方各 4 格，按槽位顺序输出已禁英雄）
        for key, x1, y1, x2, y2 in self._ban_boxes(sx, sy):
            crop = self._crop(frame, x1 + ox, y1 + oy, x2 + ox, y2 + oy)
            if crop is None:
                if collect_sig:
                    sig_parts.append(np.zeros(CACHE_THUMB * CACHE_THUMB, dtype=np.float32))
                continue
            kind, cands = self._cell_payload(key, crop)
            if collect_sig:
                cached = self._cache.get(key)
                sig_parts.append(cached[0] if cached is not None else np.zeros(CACHE_THUMB * CACHE_THUMB, dtype=np.float32))
            if kind != "slot" or len(cands) < 2:
                continue
            name, score = cands[0]
            margin = score - cands[1][1]
            if not _is_confident(score, margin, score_min=SLOT_ACCEPT_SCORE, margin_min=SLOT_ACCEPT_MARGIN):
                continue
            if key[1] == "ally":
                state.bans_ally.append(name)
            else:
                state.bans_enemy.append(name)

        # 3) 阵容槽（未选时为空位 ""）
        picks_ally = [""] * 5
        picks_enemy = [""] * 5
        for key, x1, y1, x2, y2 in self._lineup_boxes(sx, sy):
            crop = self._crop(frame, x1 + ox, y1 + oy, x2 + ox, y2 + oy)
            if crop is None:
                if collect_sig:
                    sig_parts.append(np.zeros(CACHE_THUMB * CACHE_THUMB, dtype=np.float32))
                continue
            kind, cands = self._cell_payload(key, crop)
            if collect_sig:
                cached = self._cache.get(key)
                sig_parts.append(cached[0] if cached is not None else np.zeros(CACHE_THUMB * CACHE_THUMB, dtype=np.float32))
            if kind != "slot" or len(cands) < 2:
                continue
            name, score = cands[0]
            margin = score - cands[1][1]
            if not _is_confident(score, margin, score_min=SLOT_ACCEPT_SCORE, margin_min=SLOT_ACCEPT_MARGIN):
                continue
            if key[1] == "ally":
                picks_ally[key[2]] = name
            else:
                picks_enemy[key[2]] = name
        state.picks_ally = picks_ally
        state.picks_enemy = picks_enemy

        state.signature = precomputed_sig if precomputed_sig is not None else (np.concatenate(sig_parts) if sig_parts else None)
        self._last_analyze_sec = time.time() - t0
        return state
