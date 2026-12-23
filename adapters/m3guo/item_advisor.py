"""对局内出装建议（纯本地确定性规则，零成本、可测试）。

输入：当前金币、玩家英雄、已识别到的敌方英雄、KDA、对局时间。
输出：目标完整装备 + 当前这笔钱该怎么花：
- 金币够整件 → 直接出完整装备；
- 金币不够 → 先出过渡装/小件，并告诉他攒到多少钱出哪件完整装备；
- 根据敌方阵容（法系/控制、物理爆发、肉盾、治疗）与局势（顺风/均势/逆风）切换目标装备。

所有装备价格来自梦三国2官网资料/更新公告，版本变动只需维护 ROUTES 表。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ItemRoute:
    """一条出装路线：name 为最终完整装备，steps 为从过渡装到完整装备的升序台阶。"""

    name: str
    cost: int
    steps: tuple[tuple[str, int], ...]
    reason: str


# 装备路线（价格单位：金；steps 含最终完整装备，按价格升序）
ROUTES: dict[str, ItemRoute] = {
    "抵挡*红龙鳞甲": ItemRoute(
        "抵挡*红龙鳞甲",
        5075,
        (
            ("抗魔皮甲", 450),
            ("速度之靴", 500),
            ("法力*紫金靴", 1750),
            ("诸侯王冠", 2000),
            ("抵挡*红龙鳞甲", 5075),
        ),
        "红龙鳞甲挡指向技能，生存拉满",
    ),
    "御魔*青钢枪": ItemRoute(
        "御魔*青钢枪",
        3800,
        (
            ("力量战斧", 1000),
            ("砍刀", 1200),
            ("御魔*青钢枪", 3800),
        ),
        "青钢枪免控，专治法系控制",
    ),
    "真*无双刃盾": ItemRoute(
        "真*无双刃盾",
        7000,
        (
            ("抗魔皮甲", 450),
            ("格挡*无双钢盾", 2225),
            ("反射*钢刺刃盾", 3400),
            ("真*无双刃盾", 7000),
        ),
        "无双刃盾反伤格挡，克制物理爆发",
    ),
    "破防*碎甲之锥": ItemRoute(
        "破防*碎甲之锥",
        2525,
        (
            ("龙枪", 1600),
            ("破防*碎甲之锥", 2525),
        ),
        "碎甲破甲，专打对面肉盾",
    ),
    "霜环*玄冰银光铠": ItemRoute(
        "霜环*玄冰银光铠",
        4700,
        (
            ("抗魔皮甲", 450),
            ("防御盔甲", 1400),
            ("神界法杖", 2300),
            ("霜环*玄冰银光铠", 4700),
        ),
        "冰甲减速减攻速，保命又留人",
    ),
    "永生*玄武之盾": ItemRoute(
        "永生*玄武之盾",
        5100,
        (
            ("抗魔皮甲", 450),
            ("血石", 1100),
            ("魔界巨斧", 3100),
            ("永生*玄武之盾", 5100),
        ),
        "玄武盾撑血撑回复，前排顶得住",
    ),
    "瞬移*疾电靴": ItemRoute(
        "瞬移*疾电靴",
        3200,
        (
            ("速度之靴", 500),
            ("闪耀之石", 2150),
            ("瞬移*疾电靴", 3200),
        ),
        "跳石先手开团兼逃生",
    ),
    "闪耀之石": ItemRoute(
        "闪耀之石",
        2150,
        (
            ("速度之靴", 500),
            ("闪耀之石", 2150),
        ),
        "跳石先手开团兼逃生",
    ),
    "金沙影": ItemRoute(
        "金沙影",
        7000,
        (
            ("猎空爪", 500),
            ("俸禄*御赐手套", 2000),
            ("金沙影", 7000),
        ),
        "金沙影刷钱快、打野疼",
    ),
    "治疗*麒麟血魄": ItemRoute(
        "治疗*麒麟血魄",
        5150,
        (
            ("抗魔皮甲", 450),
            ("血石", 1100),
            ("治疗*麒麟血魄", 5150),
        ),
        "麒麟血魄回血续航，团战更耐打",
    ),
    "专属武器": ItemRoute(
        "专属武器",
        5900,
        (
            ("抗魔皮甲", 450),
            ("速度之靴", 500),
            ("专属武器", 5900),
        ),
        "顺风补专属，技能伤害上一个台阶",
    ),
}

# 英雄威胁标签（按梦三国2 英雄定位粗分；未收录英雄按战士/物理处理）
_TAG_GROUPS: dict[str, str] = {
    "magic": (
        "甄宓 荀彧 曹冲 司马昭 梦*郭嘉 梦*司马昭 曹丕 程昱 李典 郭嘉 司马懿 曹植 曹操 梦*曹操 "
        "马谡 梦*庞统 黄月英 诸葛亮 徐庶 庞统 法正 糜竺 马良 梦*刘璋 梦*祝融 梦*小乔 梦*张昭 "
        "梦*孙玲珑 梦*孙权 小乔 周瑜 张昭 张纮 大乔 吴凤熙 孙玲珑 灵音 顾雍 吕梦茹 孙权 梦*周瑜 "
        "袁绍 祝融 袁术 左慈 梦*袁绍 张角 刘表 贾诩 于吉 张鲁 梦*蔡文姬 蔡文姬 王元姬 刘协 "
        "孔融 貂蝉 左月 水镜先生 应龙 曹节 孙鲁班 陆逊"
    ),
    "control": (
        "曹操 司马懿 郭嘉 梦*郭嘉 曹仁 曹洪 李典 曹丕 甄宓 墨子 张飞 梦*张飞 诸葛亮 黄月英 "
        "关羽 梦*关羽 法正 刘禅 梦*刘禅 董卓 吕布 孙策 孙坚 黄盖 周泰 太史慈 程普 张昭 大乔 "
        "小乔 梦*小乔 袁术 张角 张鲁 华佗 蔡文姬 梦*蔡文姬 辛宪英 梦*辛宪英 刘璋 梦*刘璋 "
        "左慈 于吉 贾诩 貂蝉 孟获 祝融 梦*祝融 刘协 孔融 应龙 张绣 孙权 梦*孙权 周瑜 梦*周瑜 "
        "张纮 鲁肃 灵音 顾雍 水镜先生 左月 王元姬"
    ),
    "tank": (
        "许褚 梦*许褚 典韦 曹仁 曹洪 夏侯惇 庞德 梦*庞德 周泰 孙坚 黄盖 程普 董卓 孟获 潘凤 "
        "邢道荣 文丑 张飞 梦*张飞 刘禅 梦*刘禅 墨子 魏延 高顺 孙策 华雄 应龙"
    ),
    "support": (
        "华佗 蔡文姬 梦*蔡文姬 辛宪英 梦*辛宪英 顾雍 灵音 大乔 张纮 鲁肃 糜竺 刘备 梦*刘备 "
        "萝莉 梦*萝莉 刘协 孔融 水镜先生 左月 王元姬 张鲁 张莺莺 刘禅 梦*刘禅 荀彧 糜竺"
    ),
    "adc": (
        "黄忠 孙尚香 马岱 马云禄 黄舞蝶 韩当 步婉 太史慈 马腾 公孙瓒 蒲元 夏侯渊"
    ),
    "assassin": (
        "梦*孙策 于禁 乐进 马超 梦*马超 赵云 关羽 梦*关羽 关凤 姜维 梦*姜维 张郃 钟会 卞玉儿 甘宁 "
        "梦*甘宁 凌统 梦*凌统 孙策 文鸯 张绣 布小蛮 吕轲 吕布 貂蝉 张辽 邓艾 周仓 曹彰 徐晃 文丑"
    ),
    "fighter": (
        "乐进 张辽 徐晃 曹彰 邓艾 关羽 魏延 赵统 周仓 关平 吕蒙 孙桓 颜良 文丑 潘凤 华雄 "
        "高顺 邢道荣 马超 赵云 吕布 张绣 孙策 曹洪 夏侯惇 典韦"
    ),
}


def _build_hero_tags() -> dict[str, set[str]]:
    tags: dict[str, set[str]] = {}
    for tag, names in _TAG_GROUPS.items():
        for name in names.split():
            tags.setdefault(name, set()).add(tag)
    return tags


HERO_TAGS: dict[str, set[str]] = _build_hero_tags()


def normalize_hero_name(name: str) -> str:
    return (name or "").replace("＊", "*").replace(" ", "").strip()


def hero_role(hero: str) -> str:
    """推断玩家英雄定位：support / tank / mage / assassin / adc / physical。

    优先使用官方 AI 资料库（positions + wuLi/faShu）推断，避免手写标签与官方定位漂移；
    资料库未收录或为空时回退到本地 HERO_TAGS。
    """
    name = normalize_hero_name(hero)
    if name:
        try:
            from adapters.m3guo import ai_kb

            kb_role = ai_kb.role_hint(name)
            if kb_role:
                return kb_role
        except Exception:
            pass
    tags = HERO_TAGS.get(name, set())
    if "support" in tags:
        return "support"
    if "tank" in tags:
        return "tank"
    if "magic" in tags:
        return "mage"
    if "assassin" in tags:
        return "assassin"
    if "adc" in tags:
        return "adc"
    return "physical"


def classify_situation(kills: int, deaths: int, assists: int, gold: int, match_time_sec: float) -> str:
    """局势判断：顺风 / 均势 / 逆风（基于 KDA 差与每分钟经济）。"""
    kda_score = (kills + 0.5 * assists) - deaths
    if kda_score >= 3:
        return "顺风"
    if kda_score <= -3:
        return "逆风"
    if match_time_sec >= 180:
        minute = max(match_time_sec / 60.0, 1.0)
        gpm = gold / minute
        if gpm >= 540:
            return "顺风"
        if gpm < 250:
            return "逆风"
    return "均势"


def threat_counts(enemy_heroes: list[str] | None) -> dict[str, int]:
    """统计已知敌方英雄的威胁标签数量（未知英雄按物理输出计）。"""
    counts = {"magic": 0, "control": 0, "tank": 0, "support": 0, "physical": 0}
    seen: set[str] = set()
    for raw in enemy_heroes or []:
        name = normalize_hero_name(str(raw))
        if not name or name in seen:
            continue
        seen.add(name)
        tags = HERO_TAGS.get(name)
        if not tags:
            counts["physical"] += 1
            continue
        if "magic" in tags:
            counts["magic"] += 1
        if "control" in tags:
            counts["control"] += 1
        if "tank" in tags:
            counts["tank"] += 1
        if "support" in tags:
            counts["support"] += 1
        if tags & {"adc", "assassin", "fighter", "tank"}:
            counts["physical"] += 1
    return counts


def choose_target_route(role: str, counts: dict[str, int], situation: str) -> ItemRoute:
    """按定位 + 敌方阵容 + 局势选出目标完整装备。"""
    magic = counts["magic"]
    control = counts["control"]
    physical = counts["physical"]
    tank = counts["tank"]

    # 1) 法系 / 多控：输出位优先御魔免控
    if (magic >= 2 or control >= 2) and role in ("mage", "assassin", "adc", "physical"):
        return ROUTES["御魔*青钢枪"]

    # 2) 对面肉盾多：物理位优先出破甲（肉盾本身也计入物理威胁，先判肉盾避免被保命装带偏）
    if tank >= 2 and role in ("adc", "assassin", "physical", "fighter"):
        return ROUTES["破防*碎甲之锥"]

    # 3) 对面物理爆发多：脆皮/战士优先保命装
    if physical >= 3 and role in ("assassin", "adc", "physical", "mage"):
        return ROUTES["真*无双刃盾"] if (role == "adc" and situation != "逆风") else ROUTES["抵挡*红龙鳞甲"]

    # 4) 按玩家定位
    if role == "support":
        return ROUTES["抵挡*红龙鳞甲"]
    if role == "tank":
        if control >= 2:
            return ROUTES["御魔*青钢枪"]
        if physical >= 2:
            return ROUTES["真*无双刃盾"]
        return ROUTES["抵挡*红龙鳞甲"]
    if role == "mage":
        if situation == "逆风" or physical >= 2:
            return ROUTES["抵挡*红龙鳞甲"]
        if situation == "顺风":
            return ROUTES["专属武器"]
        return ROUTES["霜环*玄冰银光铠"]
    if role == "adc":
        if physical >= 2:
            return ROUTES["抵挡*红龙鳞甲"]
        if situation == "逆风":
            return ROUTES["抵挡*红龙鳞甲"]
        if tank >= 1:
            return ROUTES["破防*碎甲之锥"]
        return ROUTES["金沙影"] if situation == "顺风" else ROUTES["闪耀之石"]
    if role == "assassin":
        if physical >= 2:
            return ROUTES["抵挡*红龙鳞甲"]
        if tank >= 1:
            return ROUTES["破防*碎甲之锥"]
        return ROUTES["闪耀之石"]
    # physical / fighter 兜底
    if physical >= 2:
        return ROUTES["抵挡*红龙鳞甲"]
    if tank >= 1:
        return ROUTES["破防*碎甲之锥"]
    return ROUTES["闪耀之石"]


# ---- 官方 AI 资料库（梦三百科）数据驱动的过渡小件与克制重排 ----
# 无 ROUTES 台阶可用的目标装，按套装伤害类型给通用过渡小件（价格取自资料库 items.json）
_TRANSITION_STEPS: dict[str, tuple[tuple[str, int], ...]] = {
    "法术": (("智慧手杖", 1000), ("抗魔皮甲", 450)),
    "物理": (("力量战斧", 1000), ("短棍", 900), ("短剑", 500)),
    "生存": (("力量战斧", 1000), ("青铜战盔", 950), ("防御盾牌", 550), ("抗魔皮甲", 450)),
    "": (("速度之靴", 500), ("抗魔皮甲", 450)),
}
_BOOTS_STEPS: tuple[tuple[str, int], ...] = (("速度之靴", 500), ("抗魔皮甲", 450))

# (条件, 需要在官方推荐序列里提前的装备关键词, 话术)
_PROMOTE_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("anti_magic", ("青钢枪", "红龙鳞甲", "赋魔披肩", "罗生镯", "玄武", "玄冰银光铠", "盘龙枪"), "对面法系/控制多先补魔抗免控"),
    ("anti_phys", ("无双刃盾", "无双光盾", "钢刺刃盾", "元帅铠", "血魔", "玄冰银光铠", "罗生镯"), "对面物理爆发多先补护甲"),
    ("anti_tank", ("碎甲之锥", "破防", "青釭剑", "圣剑", "炎龙", "破魔"), "对面肉盾多先出破甲"),
    ("behind", ("红龙鳞甲", "青钢枪", "玄武", "玄冰银光铠", "罗生镯", "血魄", "元帅铠"), "逆风先补生存"),
    ("ahead", ("专属", "落雷", "炎龙", "金光鸳鸯钺", "圣剑", "无双刃盾"), "顺风补输出"),
)
# 套装里没有对应克制装时的补充提醒（不改变当前目标，只提示后期可补）
_PROMOTE_ALTS: dict[str, str] = {
    "anti_magic": "御魔*青钢枪/抵挡*红龙鳞甲",
    "anti_phys": "真*无双刃盾/反射*钢刺刃盾",
    "anti_tank": "破防*碎甲之锥",
    "behind": "抵挡*红龙鳞甲",
    "ahead": "",
}


def _promote(items: list[tuple[str, int]], keys: tuple[str, ...]) -> bool:
    """把序列里第一个命中关键词的装备提到最前（首件是鞋则保留鞋在第一）。"""
    idx = next((i for i, (n, _p) in enumerate(items) if any(k in n for k in keys)), None)
    if idx is None:
        return False
    target = 1 if (items and "靴" in items[0][0]) else 0
    if idx <= target:
        return False
    items.insert(target, items.pop(idx))
    return True


def _apply_counter_order(
    seq: list[tuple[str, int]],
    role: str,
    counts: dict[str, int],
    situation: str,
) -> tuple[list[tuple[str, int]], list[str], list[str]]:
    """按敌方阵容/局势在官方推荐出装序列里提前克制装。

    返回 (新序列, 已提前的命中说明, 套装缺少克制装时的补充提醒)。
    """
    out = list(seq)
    hit: list[str] = []
    missing: list[str] = []

    def _cond(tag: str) -> bool:
        if tag == "anti_magic":
            return counts.get("magic", 0) + counts.get("control", 0) >= 2
        if tag == "anti_phys":
            return counts.get("physical", 0) >= 3
        if tag == "anti_tank":
            return counts.get("tank", 0) >= 2 and role in ("adc", "assassin", "physical", "fighter")
        if tag == "behind":
            return situation == "逆风"
        if tag == "ahead":
            return situation == "顺风"
        return False

    for tag, keys, desc in _PROMOTE_RULES:
        if not _cond(tag):
            continue
        if any(any(k in n for k in keys) for n, _p in out):
            if _promote(out, keys):
                hit.append(desc)
        else:
            alt = _PROMOTE_ALTS.get(tag, "")
            if alt:
                missing.append(f"{desc.split('先')[0]}，套装里没这类装，扛不住就补{alt}")
    return out, hit, missing


@dataclass
class ItemAdvice:
    gold: int
    hero: str
    role: str
    situation: str
    enemy_heroes: list[str]
    threats: dict[str, int]
    target_item: str
    target_cost: int
    buy_item: str
    buy_cost: int
    is_full_item: bool
    affordable: bool
    remaining_gold: int
    advice_text: str
    summary: str
    target_reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def key(self) -> tuple:
        return (self.buy_item, self.target_item, self.affordable, self.is_full_item, self.situation)

    def event_data(self) -> dict[str, Any]:
        return {
            "gold": self.gold,
            "buy_item": self.buy_item,
            "buy_cost": self.buy_cost,
            "target_item": self.target_item,
            "target_cost": self.target_cost,
            "is_full_item": self.is_full_item,
            "affordable": self.affordable,
            "remaining_gold": self.remaining_gold,
            "situation": self.situation,
            "role": self.role,
            "hero": self.hero,
            "enemy_heroes": list(self.enemy_heroes),
            "threats": dict(self.threats),
            "advice_text": self.advice_text,
            "summary": self.summary,
            "source": self.extra.get("source"),
            "outfit": self.extra.get("outfit"),
            "promoted": list(self.extra.get("promoted") or []),
            "tips": list(self.extra.get("tips") or []),
        }


class ItemAdvisor:
    """出装建议器：选目标装备 → 按金币决定直接出完整装或先出过渡装。"""

    def _advise_from_kb(
        self,
        *,
        gold: int,
        hero: str,
        role: str,
        situation: str,
        counts: dict[str, int],
        enemy_clean: list[str],
        owned_set: set[str] | None = None,
    ) -> ItemAdvice | None:
        """官方 AI 资料库分支：推荐套装 + 克制提前 + 金币阶段；跳过已购装备；无数据返回 None 走旧规则。"""
        from adapters.m3guo import ai_kb

        hero_clean = normalize_hero_name(hero)
        if not hero_clean or not ai_kb.has_data():
            return None
        build = ai_kb.select_build(hero_clean, role=role)
        if not build or not build.get("items"):
            return None
        owned = owned_set or set()
        owned_base = {ai_kb.strip_tier_suffix(x) for x in owned}

        def _priced_items(raw_list: list[str]) -> list[tuple[str, int]]:
            rows: list[tuple[str, int]] = []
            for nm in raw_list:
                base = ai_kb.strip_tier_suffix(nm)
                if not base or base in owned or base in owned_base:
                    continue
                price = ai_kb.item_price(base) or ai_kb.item_price(nm)
                if price:
                    rows.append((base, int(price)))
            return rows

        core_raw = list(build.get("core_items") or build["items"][:6])
        sit_raw = list(build.get("situational_items") or build["items"][6:])
        seq = _priced_items(core_raw)
        sit_seq = _priced_items(sit_raw)
        # 若主路线 6 件已全部购齐，平滑过渡到备选池
        if not seq:
            seq = sit_seq
            sit_seq = []
        if not seq:
            return None

        # 把备选池中命中的克制装也纳入重排候选，但仅当实际触发克制条件时提前到鞋后第 1 位
        combined = list(seq) + [x for x in sit_seq if x[0] not in {n for n, _ in seq}]
        order_map = {n: i for i, (n, _p) in enumerate(combined)}
        seq_promoted, promoted, missing = _apply_counter_order(combined, role, counts, situation)
        # 若触发了克制提前，严格采用重排后的顺位；否则只按 6 格主路线顺序推进
        active_seq = seq_promoted if promoted else seq
        outfit_txt = str(build.get("outfit") or f"{build.get('lane', '')}推荐套")
        reason = f"官方推荐「{outfit_txt}」"
        if promoted:
            reason += "，" + "、".join(promoted)
        if missing:
            reason += "；" + "；".join(missing)

        # 严格尊重顺位：目标始终是当前优先顺位里的首件未购装备，绝不因另一件更便宜/接近就覆盖防御克制装！
        tname, tcost = active_seq[0]
        if gold >= tcost:
            buy_name, buy_cost = tname, tcost
            is_full, affordable = True, True
            remaining = gold - tcost
            extra = f"，还剩{remaining}金" if remaining >= 500 else ""
            advice_text = f"金币{gold}够了，直接出{tname}！{reason}{extra}"
        else:
            # 优先使用 DT26 外置真实合成配件表（如 瞬移*疾电靴 -> 闪耀之石 2150 / 速度之靴 500）
            recipe_steps = [
                (cn, cp)
                for cn, cp in ai_kb.item_components(tname)
                if cn not in owned and cn not in owned_base and cp < tcost
            ]
            steps = recipe_steps
            if not steps:
                route = ROUTES.get(tname)
                if route:
                    steps = [(n, c) for n, c in route.steps if n != tname and c < tcost and n not in owned_base]
            if not steps:
                if "靴" in tname:
                    steps = [(n, c) for n, c in _BOOTS_STEPS if n not in owned_base]
                else:
                    steps = [
                        (n, c)
                        for n, c in _TRANSITION_STEPS.get(str(build.get("damage") or ""), _TRANSITION_STEPS[""])
                        if n not in owned_base
                    ]
            if not steps:
                steps = [(tname, tcost)]

            afford = [(n, c) for n, c in steps if c <= gold]
            diff = tcost - gold
            if diff <= 800 and gold >= 2000:
                # 距目标整件仅差一点点，直接攒钱合成不浪费格子
                buy_name, buy_cost = tname, tcost
                is_full, affordable = False, False
                remaining = 0
                advice_text = f"现在{gold}金，离{tname}只差{diff}金，攒着直接出！{reason}"
            elif afford:
                buy_name, buy_cost = max(afford, key=lambda x: x[1])
                is_full = buy_name == tname
                affordable = True
                remaining = max(0, gold - buy_cost)
                if is_full:
                    advice_text = f"金币{gold}够了，直接出{tname}！{reason}"
                else:
                    advice_text = f"现在{gold}金，先出{buy_name}过渡，攒够{tcost}再出{tname}！{reason}"
            else:
                buy_name, buy_cost = min(steps, key=lambda x: x[1])
                is_full, affordable = False, False
                remaining = 0
                advice_text = f"现在{gold}金，先攒{buy_cost}出{buy_name}过渡，目标{tname}！{reason}"

        enemy_txt = "、".join(enemy_clean[:5]) if enemy_clean else "暂未识别"
        threat_txt = (
            f"法系{counts['magic']} 物理{counts['physical']} 控制{counts['control']} "
            f"肉盾{counts['tank']} 辅助{counts['support']}"
        )
        buy_state = "金币足够，买得起" if affordable else f"金币不足，还差{buy_cost - gold}金"
        seq_no = order_map.get(tname, 0) + 1
        summary = (
            f"{situation}，金币{gold}，{role}位；官方推荐出装：{outfit_txt}（{build.get('damage') or ''}，"
            f"套装第{seq_no}件：{tname}）；对面已知英雄：{enemy_txt}（{threat_txt}）；"
            f"目标完整装备：{tname}（{tcost}金，{reason}）；"
            f"现在应买：{buy_name}（{buy_cost}金，{'完整装备' if is_full else '过渡装'}，{buy_state}）"
        )
        return ItemAdvice(
            gold=gold,
            hero=hero_clean,
            role=role,
            situation=situation,
            enemy_heroes=enemy_clean,
            threats=counts,
            target_item=tname,
            target_cost=tcost,
            buy_item=buy_name,
            buy_cost=buy_cost,
            is_full_item=is_full,
            affordable=affordable,
            remaining_gold=remaining,
            advice_text=advice_text,
            summary=summary,
            target_reason=reason,
            extra={
                "source": "ai_kb",
                "outfit": outfit_txt,
                "lane": build.get("lane", ""),
                "seq_index": order_map.get(tname, 0),
                "promoted": promoted,
                "tips": missing,
            },
        )

    def advise(
        self,
        *,
        gold: int,
        hero: str = "",
        enemy_heroes: list[str] | None = None,
        kills: int = 0,
        deaths: int = 0,
        assists: int = 0,
        match_time_sec: float = 0.0,
        owned_items: list[str] | None = None,
    ) -> ItemAdvice:
        gold = max(0, int(gold or 0))
        role = hero_role(hero)
        situation = classify_situation(kills, deaths, assists, gold, float(match_time_sec or 0.0))
        counts = threat_counts(enemy_heroes)
        enemy_clean = [normalize_hero_name(str(x)) for x in (enemy_heroes or []) if str(x).strip()]
        owned_set: set[str] = set()
        if owned_items:
            try:
                from adapters.m3guo import ai_kb
            except Exception:
                ai_kb = None  # type: ignore[assignment]
            for raw in owned_items:
                nm = str(raw or "").strip()
                if not nm:
                    continue
                owned_set.add(nm)
                if ai_kb is not None:
                    found = ai_kb.get_item(nm)
                    if found:
                        owned_set.add(found[0])
        # 优先用官方 AI 资料库的推荐出装（按英雄+分路+敌方阵容+金币）；数据缺失时退回旧规则
        try:
            from_kb = self._advise_from_kb(
                gold=gold,
                hero=hero,
                role=role,
                situation=situation,
                counts=counts,
                enemy_clean=enemy_clean,
                owned_set=owned_set,
            )
        except Exception:
            from_kb = None
        if from_kb is not None:
            return from_kb
        route = choose_target_route(role, counts, situation)
        if route.name in owned_set:
            # 备选路线：跳过玩家已购买的完整装
            for alt_route in ROUTES.values():
                if alt_route.name not in owned_set and alt_route.cost >= 2200:
                    route = alt_route
                    break

        near_full = False
        if gold >= route.cost:
            buy_name, buy_cost = route.name, route.cost
            is_full, affordable = True, True
            remaining = gold - route.cost
        elif gold >= 2500 and route.cost - gold <= 1200:
            # 只差一点就够完整装：别再乱买小件，攒钱直接出完整装备
            near_full = True
            buy_name, buy_cost = route.name, route.cost
            is_full, affordable = False, False
            remaining = max(0, gold - buy_cost)
        else:
            # 从路线台阶里挑“当前金币买得起的最贵过渡装”，买不起任何台阶则推荐最便宜的台阶攒钱
            steps = [(n, c) for n, c in route.steps if n != route.name and c < route.cost]
            if not steps:
                steps = [(n, c) for n, c in route.steps if n != route.name]
            affordable_steps = [(n, c) for n, c in steps if c <= gold]
            if affordable_steps:
                buy_name, buy_cost = max(affordable_steps, key=lambda x: x[1])
                is_full, affordable = False, True
            else:
                buy_name, buy_cost = min(steps, key=lambda x: x[1])
                is_full, affordable = False, False
            remaining = max(0, gold - buy_cost)

        reason = route.reason
        if is_full:
            tail = f"，还剩{remaining}金" if remaining >= 500 else ""
            advice_text = f"金币{gold}够了，直接出{route.name}！{reason}{tail}"
        elif near_full:
            advice_text = f"现在{gold}金，还差{route.cost - gold}金，攒着直接出{route.name}！{reason}"
        elif affordable:
            advice_text = f"现在{gold}金，先出{buy_name}过渡，攒够{route.cost}再出{route.name}！"
        else:
            advice_text = f"现在{gold}金，先攒{buy_cost}出{buy_name}过渡，目标{route.name}！"

        enemy_txt = "、".join(enemy_clean[:5]) if enemy_clean else "暂未识别"
        threat_txt = (
            f"法系{counts['magic']} 物理{counts['physical']} 控制{counts['control']} "
            f"肉盾{counts['tank']} 辅助{counts['support']}"
        )
        buy_state = "金币足够，买得起" if affordable else f"金币不足，还差{buy_cost - gold}金"
        summary = (
            f"{situation}，金币{gold}，{role}位；对面已知英雄：{enemy_txt}（{threat_txt}）；"
            f"目标完整装备：{route.name}（{route.cost}金，{reason}）；"
            f"现在应买：{buy_name}（{buy_cost}金，{'完整装备' if is_full else '过渡装'}，{buy_state}）"
        )
        return ItemAdvice(
            gold=gold,
            hero=normalize_hero_name(hero),
            role=role,
            situation=situation,
            enemy_heroes=enemy_clean,
            threats=counts,
            target_item=route.name,
            target_cost=route.cost,
            buy_item=buy_name,
            buy_cost=buy_cost,
            is_full_item=is_full,
            affordable=affordable,
            remaining_gold=remaining,
            advice_text=advice_text,
            summary=summary,
            target_reason=reason,
        )


def local_item_advice(**kwargs: Any) -> ItemAdvice:
    """便捷函数（单测/外部调用）。"""
    return ItemAdvisor().advise(**kwargs)
