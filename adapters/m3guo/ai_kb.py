"""《梦三国2》梦三百科·AI 智能资料库（数据驱动选人 / 出装 / 英雄问答）。

数据由 tools/fetch_m3_ai_kb.py 从 https://game.m3guo.com/ 公开静态接口抓取，落盘在
adapters/m3guo/ai_kb/m3_ai_kb.json：
  - hero.json      145 英雄定位/类型/难度/能力值
  - hero_hot.json  每日热度榜 Top20（版本强势）
  - items.json     装备价格与描述（娱乐*三国无双 DT26）
  - atlas/*.json   每英雄技能、加点顺序、各分路推荐出装（按玩家评分/使用次数排序）

本模块只做查询与打分，不依赖截图/OCR，可在单测与离线分析里直接使用。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

AI_KB_PATH = Path(__file__).resolve().parent / "ai_kb" / "m3_ai_kb.json"
MAIN_MAP_ID = "DT26"  # 娱乐*三国无双

_ROLE_LANES: dict[str, tuple[str, ...]] = {
    "mage": ("中路", "劣势路", "优势路", "打野", "辅助"),
    "adc": ("优势路", "打野", "中路", "劣势路", "辅助"),
    "assassin": ("打野", "中路", "优势路", "劣势路", "辅助"),
    "physical": ("优势路", "打野", "中路", "劣势路", "辅助"),
    "tank": ("劣势路", "辅助", "优势路", "打野", "中路"),
    "support": ("辅助", "中路", "劣势路", "优势路", "打野"),
}
_ROLE_DAMAGE: dict[str, str] = {
    "mage": "法术",
    "adc": "物理",
    "assassin": "物理",
    "physical": "物理",
    "tank": "生存",
    "support": "法术",
}
_LANE_LABEL = {
    "优势路": "优势路",
    "中路": "中路",
    "劣势路": "劣势路",
    "打野": "打野",
    "辅助": "辅助游走",
}
# 选人缺位：positions 缺哪个 → (位置标签, 说明, 对应分路)
_NEED_RULES: tuple[tuple[str, str], ...] = (
    ("核心", "优势路"),
    ("法师", "中路"),
    ("生存", "劣势路"),
    ("控制", "中路"),
    ("辅助", "辅助游走"),
)

_cached: dict[str, Any] = {"mtime": None, "kb": {}}


def _norm(name: str) -> str:
    return str(name or "").replace("＊", "*").replace(" ", "").strip()


def load_ai_kb() -> dict[str, Any]:
    """加载整合后的资料库（按文件 mtime 缓存；缺失时返回空 dict 并安静降级）。"""
    try:
        mtime = AI_KB_PATH.stat().st_mtime
    except OSError:
        return {}
    if _cached["mtime"] != mtime:
        try:
            _cached["kb"] = json.loads(AI_KB_PATH.read_text(encoding="utf-8"))
            _cached["mtime"] = mtime
        except Exception:
            _cached["kb"] = {}
    return _cached["kb"]


def has_data() -> bool:
    return bool(load_ai_kb().get("heroes"))


def get_hero(name: str) -> dict[str, Any] | None:
    kb = load_ai_kb()
    heroes = kb.get("heroes") or {}
    key = _norm(name)
    if key in heroes:
        return heroes[key]
    # 宽松匹配：OCR 可能带后缀/别名
    for k, v in heroes.items():
        if key and (key == k or (len(key) >= 2 and key in k)):
            return v
    return None


def hero_positions(name: str) -> list[str]:
    h = get_hero(name)
    return list(h.get("positions") or []) if h else []


def hot_list() -> list[dict[str, Any]]:
    return list(load_ai_kb().get("hot") or [])


def hot_rank(name: str) -> int:
    """热度榜名次（1 起）；未上榜返回 0。"""
    key = _norm(name)
    for i, row in enumerate(hot_list(), start=1):
        if _norm(row.get("name", "")) == key:
            return i
    return 0


def item_price(name: str) -> int | None:
    info = (load_ai_kb().get("items") or {}).get(_norm(name))
    if not info:
        return None
    price = int(info.get("price") or 0)
    return price if price > 0 else None


def _best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return min(rows, key=lambda r: (int(r.get("rank") or 99), -float(r.get("score") or 0)))


def select_build(hero: str, role: str = "", lane: str = "") -> dict[str, Any] | None:
    """选官方推荐出装套：按玩家英雄定位映射分路，优先与英雄伤害类型一致的套装。

    返回 {lane, outfit, flow, damage, score, items:[装备名...]}；无数据返回 None。
    """
    h = get_hero(hero)
    if not h:
        return None
    lanes = (h.get("builds") or {}).get(MAIN_MAP_ID) or {}
    if not lanes:
        return None
    want_damage = _ROLE_DAMAGE.get(role, "")
    order: list[str] = []
    if lane and lane in lanes:
        order.append(lane)
    for ln in _ROLE_LANES.get(role, ()):  # 角色映射分路优先
        if ln in lanes and ln not in order:
            order.append(ln)
    for ln in lanes:
        if ln not in order:
            order.append(ln)

    chosen: dict[str, Any] | None = None
    chosen_lane = ""
    for ln in order:
        rows = lanes.get(ln) or []
        matched = [r for r in rows if want_damage and r.get("damage") == want_damage]
        pick = _best_row(matched) or (_best_row(rows) if ln == order[-1] else None)
        if pick is not None:
            chosen, chosen_lane = pick, ln
            break
    if chosen is None:
        return None
    items = [str(x) for x in (chosen.get("items") or []) if str(x).strip()]
    return {
        "lane": chosen_lane,
        "outfit": str(chosen.get("outfit") or ""),
        "flow": str(chosen.get("flow") or ""),
        "damage": str(chosen.get("damage") or ""),
        "score": float(chosen.get("score") or 0),
        "items": items,
    }


def hero_skill_text(name: str) -> str:
    h = get_hero(name)
    if not h:
        return ""
    order = str(h.get("skill_order") or "").strip()
    skills = h.get("skills") or []
    parts = []
    for s in skills:
        key = str(s.get("key") or "")
        nm = str(s.get("name") or "")
        desc = str(s.get("desc") or "").replace("\n", " ").strip()
        if nm:
            parts.append(f"{key}={nm}（{desc[:46]}）" if desc else f"{key}={nm}")
    order_txt = f"加点顺序{order}；" if order else ""
    return order_txt + "；".join(parts)


def role_hint(name: str) -> str:
    """仅凭资料库 positions/能力值推断定位（供 hero_brief 等离线场景用，不依赖 item_advisor）。"""
    h = get_hero(name)
    if not h:
        return ""
    pos = set(h.get("positions") or [])
    if "核心" in pos:
        try:
            return "adc" if float(h.get("wuLi") or 0) >= float(h.get("faShu") or 0) else "mage"
        except Exception:
            return "adc"
    if "生存" in pos:
        return "tank"
    if "法师" in pos:
        return "mage"
    if "辅助" in pos:
        return "support"
    return "physical"


def hero_brief(name: str, with_build: bool = True, with_skills: bool = False) -> str:
    """单英雄一句话资料（供 RAG / LLM 提示词使用）。无资料返回空串。"""
    h = get_hero(name)
    if not h:
        return ""
    disp = _norm(name)
    pos = "/".join(h.get("positions") or []) or "未知"
    htype = str(h.get("heroType") or "").strip()
    rk = hot_rank(disp)
    bits = [f"{disp}（{pos}{('，' + htype) if htype else ''}，热度{rk if rk else '未上榜'}"]
    if with_build:
        b = select_build(disp, role=role_hint(disp))
        if b:
            bits.append(f"；推荐{b['outfit']}：{'→'.join(b['items'][:5])}")
    bits.append("）")
    text = "".join(bits)
    if with_skills:
        sk = hero_skill_text(disp)
        if sk:
            text += f"；技能：{sk}"
    return text


def draft_roles_text(available: list[str], max_items: int = 30) -> str:
    """可选池英雄的定位/热度速览（给 state_summary 用，紧凑）。"""
    out = []
    for nm in available[:max_items]:
        h = get_hero(nm)
        if not h:
            continue
        pos = "/".join(h.get("positions") or [])
        rk = hot_rank(nm)
        tag = f"{nm}({pos}{',热' + str(rk) if rk else ''})"
        out.append(tag)
    return "、".join(out)


def _ally_needs(picked_ally: list[str], picked_enemy: list[str]) -> tuple[list[str], str, str]:
    """根据我方已选阵容返回 (需要补的 positions 列表, 位置标签, 依据说明)。"""
    ally_pos: set[str] = set()
    for nm in picked_ally:
        ally_pos |= set(hero_positions(nm))
    n_ally = len([x for x in picked_ally if x])

    if n_ally >= 5:
        return (["核心", "控制"], "团战", "阵容已齐，补强团战")
    if n_ally == 0:
        # 第一手：优先版本强势核心/法师
        return (["核心", "法师"], "优势路", "缺核心输出")
    for pos, lane in _NEED_RULES:
        if pos not in ally_pos:
            label = "缺" + ("前排" if pos == "生存" else pos)
            return ([pos], lane, label)
    # 五个定位都有人：补控制
    return (["控制"], "中路", "缺控制")


def recommend_draft_picks(
    available: list[str],
    picked_ally: list[str] | None = None,
    picked_enemy: list[str] | None = None,
    top_n: int = 3,
) -> list[tuple[str, float, str]]:
    """从“头像亮着可选”的英雄里打分挑首选/备选，返回 [(英雄名, 分数, 理由)]。

    打分依据：是否补我方缺位（positions）+ 版本热度榜 + 对面阵容克制 + 难度 + 避免与我方重复定位。
    只会返回 available 里的原始名字（保持可选池顺序稳定）。
    """
    avail = [str(x).strip() for x in (available or []) if str(x).strip()]
    if not avail:
        return []
    ally = [str(x).strip() for x in (picked_ally or []) if str(x).strip()]
    enemy = [str(x).strip() for x in (picked_enemy or []) if str(x).strip()]
    needs, lane_label, need_desc = _ally_needs(ally, enemy)

    enemy_pos: dict[str, int] = {}
    for nm in enemy:
        for p in hero_positions(nm):
            enemy_pos[p] = enemy_pos.get(p, 0) + 1
    ally_pos_list = [set(hero_positions(nm)) for nm in ally]

    scored: list[tuple[str, float, str]] = []
    for idx, nm in enumerate(avail):
        h = get_hero(nm)
        if h is None:
            scored.append((nm, 0.6 - idx * 0.001, "可选池备选"))
            continue
        pos = set(h.get("positions") or [])
        score = 1.0
        reasons: list[str] = []

        hit_needs = [p for p in needs if p in pos]
        if hit_needs:
            score += 3.0 * len(hit_needs)
        elif needs:
            score -= 0.8  # 不补缺位
        rk = hot_rank(nm)
        if rk:
            score += 2.4 - (rk - 1) * 0.07
        else:
            score += 0.2
        # 对面阵容：多控→要能站住的；多前排→要输出核心；多法师→要核心/生存
        if enemy_pos.get("控制", 0) >= 2 and "生存" in pos:
            score += 1.1
            reasons.append("对面多控")
        if enemy_pos.get("生存", 0) >= 2 and "核心" in pos:
            score += 1.0
            reasons.append("打对面多前排")
        if enemy_pos.get("法师", 0) >= 2 and ({"核心", "生存"} & pos):
            score += 0.5
        # 与我方已选定位完全重复：扣分（避免双法师/双辅助）
        if ally_pos_list and any(pos and pos == ap for ap in ally_pos_list):
            score -= 0.7
        # 难度低更易上手（新手友好）
        try:
            if float(h.get("difficulty") or 0) and float(h.get("difficulty")) <= 4:
                score += 0.2
        except Exception:
            pass
        # 理由
        head = []
        if any(p in pos for p in needs):
            p = next(p for p in needs if p in pos)
            head.append("补" + ("前排" if p == "生存" else p))
        elif needs:
            head.append("补位备选")
        if rk:
            head.append(f"热度榜第{rk}")
        if reasons:
            head.append("/".join(reasons))
        if not head:
            head.append("定位互补")
        scored.append((nm, score - idx * 0.001, "，".join(head)))
    scored.sort(key=lambda x: -x[1])
    return scored[: max(1, top_n)]


def draft_pick_line(
    available: list[str],
    picked_ally: list[str] | None = None,
    picked_enemy: list[str] | None = None,
) -> tuple[str, list[tuple[str, float, str]]]:
    """本地选人建议一句话 + 打分列表（只在 available 里）。"""
    picks = recommend_draft_picks(available, picked_ally, picked_enemy)
    if not picks:
        return "选人阶段，等我认全头像再给你推荐。", picks
    ally = [x for x in (picked_ally or []) if x]
    enemy = [x for x in (picked_enemy or []) if x]
    _needs, lane_label, need_desc = _ally_needs(ally, enemy)
    pick, _score, reason = picks[0]
    alt = picks[1][0] if len(picks) > 1 else ""
    enemy_txt = f"，对面有{'、'.join(picked_enemy[:3])}" if picked_enemy else ""
    line = f"我们{lane_label}{need_desc}，头像亮着的里面{pick}不错（{reason}）"
    if alt:
        line += f"，备选{alt}"
    return line + f"{enemy_txt}，可以选它！", picks
