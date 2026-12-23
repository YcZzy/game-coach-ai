"""小地图敌方英雄识别与玩家位置估计（纯 OpenCV 传统视觉，零模型权重）。

画面特征（2560x1440 第一视角标定，默认小地图 ROI 342x334）：
- 敌方英雄：小地图上的圆形头像 + 亮红色外环（半径约 12~16px，随分辨率等比缩放）；
- 友方英雄：相同圆形头像 + 亮绿色外环（仅用于区分，不作为告警目标）；
- 玩家当前位置：小地图上的白色矩形视野框，取框中心近似玩家位置；
- 敌方建筑/野怪点：红色菱形、恶魔头图标，红色连成片且圆环内部也是红色，
  用"环形匹配得分高 + 圆内红色占比低"两个条件过滤。

实现：对"严格亮红"二值掩码做多个半径的环形卷积（等价于环形模板匹配），
峰值即红环中心，比 Hough 圆检测在小尺寸低对比图标上更稳定、且可微秒级常驻快通道。
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

# 参考分辨率下的小地图裁剪宽度（2560x1440 窗口实测），其余分辨率按比例缩放半径
REF_MINIMAP_WIDTH = 342.0
RING_RADII = (12.5, 13.5, 14.5, 15.5)
RING_HALF_THICKNESS = 1.5
RING_SCORE_THRESHOLD = 0.34
INNER_RED_MAX = 0.06
MIN_RING_COVERAGE = 0.5
NMS_RADIUS_PX = 10.0
# 两名敌方英雄站位重叠时：第二个红环被主环压住一部分，峰值更低。
# 做法：先按原阈值找主环，把主环所在的环带从红色掩码里扣掉，
# 再在残差图上用更低阈值找第二环心（残差里只剩第二环露出来的弧段）。
OVERLAP_SCORE_THRESHOLD = 0.20
OVERLAP_MIN_COVERAGE = 0.40
OVERLAP_MIN_DIST_PX = 4.0
OVERLAP_MAX_DIST_PX = 14.0
OVERLAP_BAND_PX = (11.5, 16.5)
OVERLAP_MAX_ROUNDS = 3


class EnemyMarker(NamedTuple):
    """小地图上检测到的一个敌方红环（坐标归一化到小地图宽高）。"""

    x: float
    y: float
    hero: str | None = None
    hero_score: float = 0.0
    ring_score: float = 0.0


@functools.lru_cache(maxsize=16)
def _ring_kernels(scale: float) -> tuple[Any, ...]:
    import numpy as np

    half_extent = RING_RADII[-1] * scale + 4.0
    size = int(half_extent * 2) | 1
    if size < 9:
        size = 9
    yy, xx = np.mgrid[0:size, 0:size]
    c = size // 2
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    half_thickness = max(1.2, RING_HALF_THICKNESS * scale)
    kernels = []
    for rad in RING_RADII:
        r = rad * scale
        k = ((d >= r - half_thickness) & (d <= r + half_thickness)).astype(np.float32)
        total = float(k.sum())
        if total > 0:
            kernels.append(k / total)
    return tuple(kernels)


@functools.lru_cache(maxsize=16)
def _inner_kernel(scale: float) -> Any:
    import numpy as np

    rad = max(2, int(round(6 * scale)))
    size = rad * 2 + 1
    yy, xx = np.mgrid[0:size, 0:size]
    c = rad
    k = (((xx - c) ** 2 + (yy - c) ** 2) <= rad * rad).astype(np.float32)
    return k / float(k.sum())


def _minimap_crop(frame: Any, region: dict[str, float]) -> Any:
    from adapters.m3guo.capture import crop_region

    return crop_region(frame, region)


@functools.lru_cache(maxsize=8)
def _grid_coords(h: int, w: int) -> tuple[Any, Any]:
    """缓存小地图坐标网格，避免每帧分配两张 float/int 大数组。"""
    import numpy as np

    return np.mgrid[0:h, 0:w]


@functools.lru_cache(maxsize=16)
def _coverage_template(scale: float, sectors: int = 16) -> tuple[int, Any, Any]:
    """预计算环形扇区偏移索引，避免每候选环每帧重复 mgrid/sqrt/arctan2。"""
    import numpy as np

    r0, r1 = 11.0 * scale, 17.0 * scale
    R = int(math.ceil(r1))
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    d = np.sqrt(xx * xx + yy * yy)
    band = (d >= r0) & (d <= r1)
    ang = (np.arctan2(yy, xx) + math.pi) / (2.0 * math.pi)
    buckets = (np.floor(ang * sectors).astype(np.int32) % sectors)
    return R, band, buckets


def _red_mask(crop: Any) -> Any:
    """严格亮红掩码：直接通道切片减少 cv2.split 与多余数组分配。"""
    import numpy as np

    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    return ((r > 150) & ((r - g) > 80) & ((r - b) > 70)).astype(np.float32)


def _ring_coverage(red: Any, x: int, y: int, scale: float, sectors: int = 16) -> float:
    """统计红环在圆周 16 个扇区中的覆盖比例：真环绕圈连贯，红点团只占少数扇区。"""
    import numpy as np

    h, w = red.shape
    R, band_tpl, buckets_tpl = _coverage_template(round(scale, 3), sectors)
    y0, y1 = max(0, y - R), min(h, y + R + 1)
    x0, x1 = max(0, x - R), min(w, x + R + 1)
    ty0, ty1 = y0 - (y - R), y1 - (y - R)
    tx0, tx1 = x0 - (x - R), x1 - (x - R)
    sub = red[y0:y1, x0:x1]
    active = band_tpl[ty0:ty1, tx0:tx1] & (sub > 0)
    if not active.any():
        return 0.0
    return int(np.unique(buckets_tpl[ty0:ty1, tx0:tx1][active]).size) / float(sectors)


def _ring_score_maps(red: Any, scale: float) -> tuple[Any, Any]:
    """返回 (红环匹配得分图, 圆内红色占比图)。"""
    import cv2
    import numpy as np

    h, w = red.shape
    best = np.zeros((h, w), dtype=np.float32)
    for k in _ring_kernels(round(scale, 3)):
        np.maximum(best, cv2.filter2D(red, -1, k, borderType=cv2.BORDER_CONSTANT), out=best)
    inner = cv2.filter2D(red, -1, _inner_kernel(round(scale, 3)), borderType=cv2.BORDER_CONSTANT)
    return best, inner


def _detect_ring_centers(red: Any, scale: float) -> list[tuple[int, int, float]]:
    """从红色掩码取红环中心：先取主环，再扣掉主环环带后在残差图上找重叠的第二环。"""
    import numpy as np

    h, w = red.shape
    best, inner = _ring_score_maps(red, scale)

    ys, xs = np.where(best >= RING_SCORE_THRESHOLD)
    kept: list[tuple[int, int, float]] = []
    nms = NMS_RADIUS_PX * scale
    if len(xs):
        order = np.argsort(-best[ys, xs])
        for idx in order:
            x, y = int(xs[idx]), int(ys[idx])
            if float(inner[y, x]) > INNER_RED_MAX:
                continue
            if any((x - kx) ** 2 + (y - ky) ** 2 <= nms * nms for kx, ky, _ in kept):
                continue
            if _ring_coverage(red, x, y, scale) < MIN_RING_COVERAGE:
                continue
            kept.append((x, y, float(best[y, x])))
    if not kept:
        return kept

    # 残差图：把已识别环所在的环带像素清零，剩下的红色弧段若还能凑成一圈，就是被遮挡的第二个敌人
    residual = red.copy()
    yy, xx = _grid_coords(h, w)
    r0, r1 = OVERLAP_BAND_PX[0] * scale, OVERLAP_BAND_PX[1] * scale

    def zero_band(cx: float, cy: float) -> None:
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        residual[(d >= r0) & (d <= r1)] = 0.0

    for x, y, _score in kept:
        zero_band(x, y)
    min_sep_sq = (OVERLAP_MIN_DIST_PX * scale) ** 2
    max_dist_sq = (OVERLAP_MAX_DIST_PX * scale) ** 2
    for _round in range(OVERLAP_MAX_ROUNDS):
        rbest, rinner = _ring_score_maps(residual, scale)
        ys2, xs2 = np.where(rbest >= OVERLAP_SCORE_THRESHOLD)
        if len(xs2) == 0:
            break
        added: tuple[int, int, float] | None = None
        for idx in np.argsort(-rbest[ys2, xs2]):
            x, y = int(xs2[idx]), int(ys2[idx])
            # 重叠环必须贴着已有环（真正相隔较远的环应能以主环阈值独立检出，不会依赖残差通道）
            dists = [(x - kx) ** 2 + (y - ky) ** 2 for kx, ky, _ in kept]
            if min(dists) < min_sep_sq or min(dists) > max_dist_sq:
                continue
            if float(rinner[y, x]) > INNER_RED_MAX:
                continue
            if _ring_coverage(residual, x, y, scale) < OVERLAP_MIN_COVERAGE:
                continue
            added = (x, y, float(rbest[y, x]))
            break
        if added is None:
            break
        kept.append(added)
        zero_band(added[0], added[1])
    return kept


def detect_enemy_details(frame: Any, region: dict[str, float], identify_heroes: bool = True) -> list[EnemyMarker]:
    """检测小地图上的敌方红环，并可选识别圈内头像对应的英雄名。"""
    try:
        import cv2  # noqa: F401
        import numpy as np  # noqa: F401
    except ImportError:
        return []

    crop = _minimap_crop(frame, region)
    if crop is None or getattr(crop, "size", 0) == 0:
        return []
    h, w = crop.shape[:2]
    if w < 64 or h < 64:
        return []
    scale = w / REF_MINIMAP_WIDTH
    red = _red_mask(crop)
    centers = _detect_ring_centers(red, scale)

    matcher = None
    if identify_heroes:
        try:
            from adapters.m3guo.hero_matcher import get_matcher

            matcher = get_matcher()
            if not matcher.available:
                matcher = None
        except Exception:
            matcher = None

    markers: list[EnemyMarker] = []
    for x, y, ring_score in centers:
        hero: str | None = None
        hero_score = 0.0
        if matcher is not None:
            matched = matcher.match_avatar(crop, x, y, scale=scale)
            if matched is not None:
                hero, hero_score = matched[0], matched[1]
        markers.append(EnemyMarker(x=x / w, y=y / h, hero=hero, hero_score=hero_score, ring_score=ring_score))
    return markers


def detect_enemy_markers(frame: Any, region: dict[str, float]) -> list[tuple[float, float]]:
    """检测小地图上的敌方英雄红圈，返回归一化坐标列表 [(x, y), ...]。"""
    return [(m.x, m.y) for m in detect_enemy_details(frame, region, identify_heroes=False)]


def detect_green_ally_rings(frame: Any, region: dict[str, float]) -> list[tuple[float, float]]:
    """检测小地图上的绿色友方圆环（返回归一化坐标列表），用于区分玩家本体与队友人数。"""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    crop = _minimap_crop(frame, region)
    if crop is None or getattr(crop, "size", 0) == 0:
        return []
    h, w = crop.shape[:2]
    if w < 64 or h < 64:
        return []
    scale = w / REF_MINIMAP_WIDTH
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    green = ((g > 150) & ((g - r) > 65) & ((g - b) > 55)).astype(np.float32)
    best, inner = _ring_score_maps(green, scale)
    ys, xs = np.where(best >= RING_SCORE_THRESHOLD)
    kept: list[tuple[int, int]] = []
    nms = NMS_RADIUS_PX * scale
    if len(xs):
        for idx in np.argsort(-best[ys, xs]):
            x, y = int(xs[idx]), int(ys[idx])
            if float(inner[y, x]) > INNER_RED_MAX:
                continue
            if any((x - kx) ** 2 + (y - ky) ** 2 <= nms * nms for kx, ky in kept):
                continue
            if _ring_coverage(green, x, y, scale) < MIN_RING_COVERAGE:
                continue
            kept.append((x, y))
    return [(x / w, y / h) for x, y in kept]


def resolve_player_and_camera(
    camera_pos: tuple[float, float] | None,
    ally_positions: list[tuple[float, float]],
    prev_player_pos: tuple[float, float] | None = None,
    *,
    away_threshold: float = 0.22,
    max_step: float = 0.28,
) -> tuple[tuple[float, float] | None, bool, int]:
    """分离“玩家本体位置”与“镜头白框位置”，检测切屏离开本体状态并统计附近友军数。

    返回: (player_pos, camera_away, allies_near_count)
    """
    if not ally_positions:
        # 无法看到友方圆环时退回使用镜头位置（但无法断定切屏）
        return camera_pos, False, 0

    player_pos: tuple[float, float] | None = None
    if prev_player_pos is not None:
        # 连续帧优先选离上一可信本体最近的绿环（避免切屏时白框突然跳走把本体拉走）
        nearest = min(ally_positions, key=lambda p: math.hypot(p[0] - prev_player_pos[0], p[1] - prev_player_pos[1]))
        if math.hypot(nearest[0] - prev_player_pos[0], nearest[1] - prev_player_pos[1]) <= max_step:
            player_pos = nearest
    if player_pos is None and camera_pos is not None:
        player_pos = min(ally_positions, key=lambda p: math.hypot(p[0] - camera_pos[0], p[1] - camera_pos[1]))
    if player_pos is None:
        player_pos = ally_positions[0]

    camera_away = False
    if camera_pos is not None and player_pos is not None:
        camera_away = math.hypot(camera_pos[0] - player_pos[0], camera_pos[1] - player_pos[1]) > away_threshold

    allies_near = sum(
        1
        for p in ally_positions
        if p != player_pos and math.hypot(p[0] - player_pos[0], p[1] - player_pos[1]) <= 0.28
    )
    return player_pos, camera_away, allies_near


def detect_player_marker(frame: Any, region: dict[str, float]) -> tuple[float, float] | None:
    """通过小地图上的白色视野框定位玩家，返回框中心归一化坐标。"""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    crop = _minimap_crop(frame, region)
    if crop is None or getattr(crop, "size", 0) == 0:
        return None
    h, w = crop.shape[:2]
    b, g, r = cv2.split(crop.astype(np.int16))
    white = ((r > 200) & (g > 200) & (b > 200)).astype(np.uint8) * 255
    # 去掉贴边 UI，只保留小地图内部的白色视野框
    interior = np.zeros_like(white)
    interior[int(0.06 * h):int(0.94 * h), int(0.06 * w):int(0.94 * w)] = 255
    white &= interior
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(white, 8)
    best_area = 0
    best: tuple[float, float] | None = None
    for i in range(1, n):
        x, y, ww, hh, area = (int(v) for v in stats[i])
        if area < 18:
            continue
        if not (0.04 * w <= ww <= 0.30 * w and 0.03 * h <= hh <= 0.26 * h):
            continue
        aspect = ww / max(1, hh)
        if not (1.0 <= aspect <= 2.4):
            continue
        if area > best_area:
            best_area = area
            best = ((x + ww / 2.0) / w, (y + hh / 2.0) / h)
    return best


class MinimapEnemyTracker:
    """跟踪小地图上的敌方英雄，输出消失计时、贴近告警与存活人数估计。

    - 可见的敌方红圈通过最近邻与已有轨迹关联；
    - 某条轨迹从视野消失后开始累计 missing 秒数，供规则引擎做防 Gank 预警；
    - 我方团队击杀数（顶部"我方 N/60"）增长时，把最近刚消失的一条轨迹近似标记
      为"已阵亡"，在 respawn_sec 内不计入失踪/存活，避免把回泉水读条误报为抓人。
    """

    def __init__(
        self,
        enemy_ids: list[str] | None = None,
        danger_zone_radius: float = 0.25,
        respawn_sec: float = 25.0,
        assign_radius: float = 0.22,
    ) -> None:
        ids = enemy_ids or ["对面1号", "对面2号", "对面3号", "对面4号", "对面5号"]
        self._ids = list(ids)
        self.danger_zone_radius = danger_zone_radius
        self.respawn_sec = respawn_sec
        self.assign_radius = assign_radius
        self.tracks: dict[str, dict[str, Any]] = {}
        self._prev_team_kills: int | None = None
        self.reset()

    def reset(self) -> None:
        self.tracks = {
            eid: {"pos": None, "last_seen": None, "missing": 0.0, "dead_until": 0.0, "label": None}
            for eid in self._ids
        }
        self._prev_team_kills = None

    def display_name(self, eid: str) -> str:
        """轨迹的播报名：识别出英雄时用「对面XX」，否则回退 对面N号；重名自动加序号。"""
        label = self.tracks[eid].get("label")
        if not label:
            return eid
        same = [k for k, tr in self.tracks.items() if tr.get("label") == label]
        if len(same) > 1:
            return f"{label}{same.index(eid) + 1}"
        return str(label)

    def alive_count(self, now: float) -> int:
        return sum(1 for eid in self._ids if now >= float(self.tracks[eid]["dead_until"]))

    def update(
        self,
        now: float,
        enemy_positions: list[tuple[float, float]],
        player_pos: tuple[float, float] | None = None,
        team_kills: int | None = None,
        enemy_labels: list[str | None] | None = None,
        enemy_scores: list[float] | None = None,
    ) -> tuple[dict[str, float], list[str]]:
        dets = [(float(x), float(y)) for x, y in enemy_positions]
        labels: list[str | None] = list(enemy_labels) if enemy_labels is not None else [None] * len(dets)
        if len(labels) < len(dets):
            labels.extend([None] * (len(dets) - len(labels)))
        scores: list[float] = list(enemy_scores) if enemy_scores is not None else [0.0] * len(dets)
        if len(scores) < len(dets):
            scores.extend([0.0] * (len(dets) - len(scores)))

        # 1) 最近邻贪心匹配
        pairs: list[tuple[float, str, int]] = []
        for i, (dx, dy) in enumerate(dets):
            for eid, tr in self.tracks.items():
                pos = tr["pos"]
                if pos is None:
                    continue
                d = math.hypot(dx - pos[0], dy - pos[1])
                if d <= self.assign_radius:
                    pairs.append((d, eid, i))
        pairs.sort(key=lambda item: item[0])
        matched: dict[str, tuple[float, float]] = {}
        matched_det: dict[str, int] = {}
        used_dets: set[int] = set()
        for _d, eid, det_idx in pairs:
            if eid in matched or det_idx in used_dets:
                continue
            matched[eid] = dets[det_idx]
            matched_det[eid] = det_idx
            used_dets.add(det_idx)

        # 2) 未匹配的检测占用空闲轨迹（优先复用已过阵亡期的轨迹）
        free_ids = [eid for eid in self._ids if eid not in matched]
        free_ids.sort(
            key=lambda eid: (
                0 if now >= float(self.tracks[eid]["dead_until"]) else 1,
                0 if self.tracks[eid]["pos"] is None else 1,
            )
        )
        for i in range(len(dets)):
            if i in used_dets or not free_ids:
                break
            eid = free_ids.pop(0)
            matched[eid] = dets[i]
            matched_det[eid] = i
            used_dets.add(i)

        # 2.5) 头像识别出的英雄名挂到对应轨迹上（让播报能叫出英雄名）
        # 同一英雄只能挂一条轨迹：重叠环拆分/误匹配可能出现两处都像同一英雄，
        # 只保留匹配分最高（本帧命中优先）的那条，其余轨迹回退为「对面N号」，避免出现「赵统1/赵统2」。
        frame_scores: dict[str, float] = {}
        for eid, det_idx in matched_det.items():
            label = labels[det_idx] if det_idx < len(labels) else None
            if label:
                self.tracks[eid]["label"] = str(label)
                frame_scores[eid] = float(scores[det_idx]) if det_idx < len(scores) else 0.0
        by_label: dict[str, list[str]] = {}
        for eid, tr in self.tracks.items():
            lab = tr.get("label")
            if lab:
                by_label.setdefault(str(lab), []).append(eid)
        for eids in by_label.values():
            if len(eids) <= 1:
                continue
            winner = max(
                eids,
                key=lambda eid: (
                    1 if eid in frame_scores else 0,
                    frame_scores.get(eid, -1.0),
                    float(self.tracks[eid].get("last_seen") or 0.0),
                ),
            )
            for eid in eids:
                if eid != winner:
                    self.tracks[eid]["label"] = None

        # 3) 团队击杀增加：把最近刚消失（非可见）的轨迹近似视为阵亡
        if team_kills is not None:
            if self._prev_team_kills is None:
                self._prev_team_kills = team_kills
            elif team_kills > self._prev_team_kills:
                delta = min(5, team_kills - self._prev_team_kills)
                for _ in range(delta):
                    cands = [
                        eid
                        for eid in self._ids
                        if eid not in matched
                        and self.tracks[eid]["pos"] is not None
                        and now >= float(self.tracks[eid]["dead_until"])
                    ]
                    cands.sort(key=lambda eid: float(self.tracks[eid]["last_seen"] or 0.0), reverse=True)
                    if not cands:
                        break
                    self.tracks[cands[0]]["dead_until"] = now + self.respawn_sec
                self._prev_team_kills = team_kills

        # 4) 更新轨迹与收集结果
        missing: dict[str, float] = {}
        danger_near: list[str] = []
        for eid, tr in self.tracks.items():
            dead_until = float(tr["dead_until"])
            if dead_until and now >= dead_until:
                # 预计已复活：失踪计时从现在重新起算，避免拿旧时间戳立刻误报
                tr["dead_until"] = 0.0
                tr["last_seen"] = now
                tr["pos"] = None
                tr["missing"] = 0.0

            if eid in matched:
                pos = matched[eid]
                tr["pos"] = pos
                tr["last_seen"] = now
                tr["missing"] = 0.0
                tr["dead_until"] = 0.0
                if player_pos is not None and math.hypot(pos[0] - player_pos[0], pos[1] - player_pos[1]) <= self.danger_zone_radius:
                    danger_near.append(self.display_name(eid))
            else:
                if tr["last_seen"] is None:
                    tr["last_seen"] = now
                tr["missing"] = max(0.0, now - float(tr["last_seen"]))
                if now >= float(tr["dead_until"]) and tr["missing"] > 0.0:
                    missing[self.display_name(eid)] = float(tr["missing"])
        return missing, danger_near
