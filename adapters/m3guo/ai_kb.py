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
import re
from typing import Any

AI_KB_PATH = Path(__file__).resolve().parent / "ai_kb" / "m3_ai_kb.json"
AI_KB_DIR = AI_KB_PATH.parent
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

_cached: dict[str, Any] = {"mtime": None, "kb": {}, "no_star": {}}


def _norm(name: str) -> str:
    s = str(name or "").replace(" ", "").strip()
    for ch in ("＊", "·", "×", "•", "∗", "★", "☆"):
        s = s.replace(ch, "*")
    return s


def _rebuild_no_star_index(kb: dict[str, Any]) -> dict[str, str]:
    heroes = kb.get("heroes") or {}
    buckets: dict[str, list[str]] = {}
    for name in heroes:
        stripped = _norm(name).replace("*", "")
        if stripped:
            buckets.setdefault(stripped, []).append(name)
    # 仅在去掉 '*' 后唯一对应一个规范名时自动反查；若出现歧义优先带 '*' 的变体需调用方明示
    out: dict[str, str] = {}
    for stripped, names in buckets.items():
        if len(names) == 1:
            out[stripped] = names[0]
    return out


def clean_text(text: str) -> str:
    """清理官方静态数据里的内部资源路径、占位符和多余空行，适合展示与语音播报。"""
    s = str(text or "")
    s = re.sub(r"pUI/[^\s|]+\|e?", "", s)
    s = s.replace("<CastTime>", "短暂").replace("<EffectTime>", "一定")
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"[ \t]*\n[ \t]*", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _compact_one_line(text: str, max_len: int = 120) -> str:
    s = clean_text(text).replace("\n", "，")
    s = re.sub(r"，{2,}", "，", s).strip("， ")
    if len(s) > max_len:
        s = s[:max_len].rstrip("，； ") + "…"
    return s


def load_ai_kb() -> dict[str, Any]:
    """加载整合后的资料库（按文件 mtime 缓存；缺失时返回空 dict 并安静降级）。"""
    try:
        mtime = AI_KB_PATH.stat().st_mtime
    except OSError:
        return {}
    if _cached["mtime"] != mtime:
        try:
            kb_data = json.loads(AI_KB_PATH.read_text(encoding="utf-8"))
            _cached["kb"] = kb_data
            _cached["no_star"] = _rebuild_no_star_index(kb_data)
            _cached["mtime"] = mtime
        except Exception:
            _cached["kb"] = {}
            _cached["no_star"] = {}
    return _cached["kb"]


def release_cache() -> bool:
    """释放常驻内存的原始 JSON 资料库（约 10~18MB）；下次查询时自动按需重新加载。"""
    had = bool(_cached.get("kb"))
    _cached["kb"] = {}
    _cached["no_star"] = {}
    _cached["mtime"] = None
    return had


def has_data() -> bool:
    return bool(load_ai_kb().get("heroes"))


def resolve_hero_name(name: str) -> str:
    """将 OCR/口语英雄名归一化为官方资料库规范名（支持 梦关羽 -> 梦*关羽 与全角星号）。"""
    key = _norm(name)
    if not key:
        return ""
    kb = load_ai_kb()
    heroes = kb.get("heroes") or {}
    if key in heroes:
        return key
    stripped = key.replace("*", "")
    # 别名纠偏（常见 OCR/玩家口语写法）
    alias_map = {
        "墨子": "墨家传人",
        "左慈": "左辞",
    }
    if stripped in alias_map and alias_map[stripped] in heroes:
        return alias_map[stripped]
    no_star = _cached.get("no_star") or {}
    if stripped in no_star:
        return no_star[stripped]
    # 含星号/无星号子串宽松匹配（长度 >= 2 避免单字误命中）
    if len(stripped) >= 2:
        for k in heroes:
            k_stripped = _norm(k).replace("*", "")
            if key == k or (stripped in k_stripped and abs(len(k_stripped) - len(stripped)) <= 1):
                return k
    return key


def get_hero(name: str) -> dict[str, Any] | None:
    kb = load_ai_kb()
    heroes = kb.get("heroes") or {}
    resolved = resolve_hero_name(name)
    if resolved in heroes:
        return heroes[resolved]
    key = _norm(name).replace("*", "")
    for k, v in heroes.items():
        k_clean = _norm(k).replace("*", "")
        if key and len(key) >= 2 and key in k_clean:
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


_ITEM_ALIASES: dict[str, str] = {
    "跳石": "瞬移*疾电靴",
    "疾电靴": "瞬移*疾电靴",
    "飞鞋": "瞬移*飞云履",
    "红甲": "抵挡*红龙鳞甲",
    "红龙甲": "抵挡*红龙鳞甲",
    "红龙鳞甲": "抵挡*红龙鳞甲",
    "不屈巨枪": "赤红*不屈巨枪",
    "赤红巨枪": "赤红*不屈巨枪",
    "bkb": "御魔*青钢枪",
    "青钢枪": "御魔*青钢枪",
    "盘龙枪": "御魔*盘龙枪",
    "刃盾": "真*无双刃盾",
    "碎甲锥": "破防*碎甲之锥",
    "钢盾": "格挡*无双钢盾",
}

_RECIPES_PATH = Path(__file__).resolve().parent / "item_recipes.json"
_recipes_cache: dict[str, Any] = {"mtime": None, "data": {}}


def load_item_recipes() -> dict[str, dict[str, Any]]:
    """读取 DT26 外置装备合成配方（按文件 mtime 缓存，零第三方依赖）。"""
    try:
        mtime = _RECIPES_PATH.stat().st_mtime
    except OSError:
        return {}
    if _recipes_cache["mtime"] != mtime:
        try:
            raw = json.loads(_RECIPES_PATH.read_text(encoding="utf-8"))
            _recipes_cache["data"] = dict(raw.get("recipes") or {})
            _recipes_cache["mtime"] = mtime
        except Exception:
            _recipes_cache["data"] = {}
    return _recipes_cache["data"]


def item_components(name: str) -> list[tuple[str, int]]:
    """返回目标装备在 DT26 下的可购买配件 [(配件名, 价格)]（按价格降序）。"""
    found = get_item(name)
    canonical = found[0] if found else _norm(name)
    recipe = load_item_recipes().get(canonical) or {}
    comps: list[tuple[str, int]] = []
    for raw_comp in recipe.get("components") or []:
        cname = _norm(str(raw_comp))
        price = item_price(cname)
        if cname and price and price > 0:
            comps.append((cname, int(price)))
    comps.sort(key=lambda x: -x[1])
    return comps


def strip_tier_suffix(name: str) -> str:
    """去除装备高阶升级后缀（如 禁魔*噬魂古杖.3 -> 禁魔*噬魂古杖）。"""
    return re.sub(r"\.[1-5]$", "", _norm(name))


def split_build_tiers(items: list[str], *, core_limit: int = 6) -> tuple[list[str], list[str]]:
    """将官方 12 件推荐池拆分为 (core_items 6格主路线, situational_items 克制替换池)。"""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in items or []:
        base = strip_tier_suffix(str(raw))
        if not base or base in seen:
            continue
        seen.add(base)
        cleaned.append(base)
    return cleaned[:core_limit], cleaned[core_limit:]


def get_item(name: str) -> tuple[str, dict[str, Any]] | None:
    """按装备名或玩家常用简称（如 跳石/红甲/BKB）查找 DT26 装备信息。"""
    items = load_ai_kb().get("items") or {}
    key = _norm(name)
    alias_target = _ITEM_ALIASES.get(key.lower()) or _ITEM_ALIASES.get(key)
    if alias_target and alias_target in items:
        return alias_target, items[alias_target]
    if key in items:
        return key, items[key]
    for k, v in items.items():
        if key and len(key) >= 2 and key in k:
            return k, v
    return None


def item_brief(name: str) -> str:
    """单件 DT26 装备简洁说明（价格 + 定位 + 清理后的属性/效果摘要）。"""
    found = get_item(name)
    if not found:
        return ""
    disp, info = found
    price = int(info.get("price") or 0)
    pos = "/".join(info.get("positions") or []) or "通用"
    price_txt = f"{price}金币" if price > 0 else "合成卷轴/特殊"
    desc = _compact_one_line(info.get("desc") or "", max_len=110)
    return f"{disp}（{pos}，{price_txt}）：{desc}" if desc else f"{disp}（{pos}，{price_txt}）"


def load_news_entries(filename: str) -> list[dict[str, Any]]:
    """读取 recommend-maps.json / recommend-strategies.json 中有实质摘要的条目。"""
    path = AI_KB_DIR / filename
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for row in raw.get("news") or []:
        summary = clean_text(row.get("Summary") or "")
        if len(summary) < 30:
            continue
        out.append(
            {
                "title": str(row.get("Title") or "").strip(),
                "subtitle": str(row.get("Subtitle") or "").strip(),
                "tag": str(row.get("Tag") or row.get("MapName") or "").strip(),
                "summary": summary,
            }
        )
    return out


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
    # 第一轮：按角色首选分路顺序找与伤害类型完全一致的最佳套装
    for ln in order:
        rows = lanes.get(ln) or []
        matched = [r for r in rows if want_damage and r.get("damage") == want_damage]
        pick = _best_row(matched)
        if pick is not None:
            chosen, chosen_lane = pick, ln
            break
    # 第二轮：若所有分路都没有匹配 want_damage 的套装（如定位标签误差或无指定 role），
    # 优先选评分最高的主流分路套装，避免跌落到 order[-1]（如冷门辅助套）
    if chosen is None:
        if lane and lane in lanes:
            pick = _best_row(lanes.get(lane) or [])
            if pick is not None:
                chosen, chosen_lane = pick, lane
        if chosen is None:
            best_score = -1.0
            best_rank = 999
            for ln in order:
                pick = _best_row(lanes.get(ln) or [])
                if pick is None:
                    continue
                sc = float(pick.get("score") or 0)
                rk = int(pick.get("rank") or 99)
                if (sc, -rk) > (best_score, -best_rank):
                    best_score, best_rank = sc, rk
                    chosen, chosen_lane = pick, ln
    if chosen is None:
        return None
    items = [str(x) for x in (chosen.get("items") or []) if str(x).strip()]
    core_items, situational_items = split_build_tiers(items, core_limit=6)
    return {
        "lane": chosen_lane,
        "outfit": str(chosen.get("outfit") or ""),
        "flow": str(chosen.get("flow") or ""),
        "damage": str(chosen.get("damage") or ""),
        "score": float(chosen.get("score") or 0),
        "items": items,
        "core_items": core_items,
        "situational_items": situational_items,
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
        desc = _compact_one_line(s.get("desc") or "", max_len=50)
        if nm:
            parts.append(f"{key}={nm}（{desc}）" if desc else f"{key}={nm}")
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


def recommend_ban_picks(
    bans_existing: list[str] | None = None,
    preferred_heroes: list[str] | None = None,
    top_n: int = 3,
) -> list[str]:
    """根据版本热度榜推荐优先禁用英雄（排除已禁与玩家本命英雄）。"""
    excluded = {_norm(x) for x in (bans_existing or []) if str(x).strip()}
    excluded |= {_norm(x) for x in (preferred_heroes or []) if str(x).strip()}
    bans: list[str] = []
    for row in hot_list():
        nm = _norm(str(row.get("name") or ""))
        if not nm or nm in excluded or nm in bans:
            continue
        bans.append(nm)
        if len(bans) >= max(1, top_n):
            break
    return bans


_DRAFT_LINE_COUNTER = 0


def draft_pick_line(
    available: list[str],
    picked_ally: list[str] | None = None,
    picked_enemy: list[str] | None = None,
) -> tuple[str, list[tuple[str, float, str]]]:
    """本地选人建议一句话 + 打分列表（只在 available 里，轮换自然表达避免重复）。"""
    global _DRAFT_LINE_COUNTER
    picks = recommend_draft_picks(available, picked_ally, picked_enemy)
    if not picks:
        return "选人阶段，等我认全头像再给你推荐。", picks
    ally = [x for x in (picked_ally or []) if x]
    enemy = [x for x in (picked_enemy or []) if x]
    _needs, lane_label, need_desc = _ally_needs(ally, enemy)
    pick, _score, reason = picks[0]
    alt = picks[1][0] if len(picks) > 1 else ""
    enemy_txt = f"，对面有{'、'.join(enemy[:3])}" if enemy else ""
    alt_txt = f"，备选{alt}" if alt else ""
    variants = (
        f"我们{lane_label}{need_desc}，头像亮着的里面{pick}不错（{reason}）{alt_txt}{enemy_txt}，可以选它！",
        f"看阵容咱{lane_label}{need_desc}，推荐直接拿{pick}（{reason}）{alt_txt}{enemy_txt}。",
        f"这把{lane_label}正好{need_desc}，{pick}很合适（{reason}）{alt_txt}{enemy_txt}，想稳就选它。",
        f"可选池里{pick}最贴合，帮我们补{lane_label}{need_desc}（{reason}）{alt_txt}{enemy_txt}。",
    )
    line = variants[_DRAFT_LINE_COUNTER % len(variants)]
    _DRAFT_LINE_COUNTER += 1
    return line, picks
