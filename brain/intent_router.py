"""玩家自由提问意图路由（纯标准库，零模型开销）。

意图分类：
- death_autopsy      : 死因回看（“我刚才为什么死了”“刚才那波怎么打”）
- map_timing         : 地图节点/刷新时间（“几分钟刷炎魔”“熊王什么时候出”）
- item_build         : 出装/合成/价格对比（“出跳石还是红甲”“多少钱”“合成配方”）
- hero_matchup       : 英雄对位/克制/搭档（“马超怎么打诸葛亮”“对面有董卓怎么办”）
- emotional_support  : 情绪倾诉/打气（“连败心态崩了”“快夸我”“好累”）
- general_guide      : 通用玩法攻略（“逆风怎么翻盘”“新手玩什么英雄”“怎么刷钱”）
"""

from __future__ import annotations

from dataclasses import dataclass

INTENT_DEATH_AUTOPSY = "death_autopsy"
INTENT_MAP_TIMING = "map_timing"
INTENT_ITEM_BUILD = "item_build"
INTENT_HERO_MATCHUP = "hero_matchup"
INTENT_EMOTIONAL = "emotional_support"
INTENT_GENERAL_GUIDE = "general_guide"


@dataclass(slots=True)
class IntentResult:
    intent: str
    use_rag: bool = True
    use_boss_schedule: bool = False
    use_death_autopsy: bool = False
    use_item_advice: bool = False


def classify_user_intent(question: str) -> IntentResult:
    q = str(question or "").strip().lower()
    if not q:
        return IntentResult(INTENT_GENERAL_GUIDE, use_rag=False)

    if any(w in q for w in ("为什么死", "咋死的", "怎么死的", "刚才那波", "刚刚那波", "死因", "被谁杀")):
        return IntentResult(INTENT_DEATH_AUTOPSY, use_rag=False, use_death_autopsy=True)

    if any(w in q for w in ("连败", "连输", "心态崩", "好难", "好累", "打气", "安慰", "夸我", "不开心", "输惨")):
        return IntentResult(INTENT_EMOTIONAL, use_rag=False)

    if any(w in q for w in ("几分钟", "什么时候刷", "多久刷", "刷新时间", "几点刷", "熊王", "炎魔", "精元", "神符")) and any(
        w in q for w in ("时间", "分钟", "多久", "什么时候", "几点", "刷")
    ):
        return IntentResult(INTENT_MAP_TIMING, use_rag=True, use_boss_schedule=True)

    if any(w in q for w in ("出装", "买什么", "配方", "合成", "多少钱", "价格", "还是", "过渡", "出门装")):
        return IntentResult(INTENT_ITEM_BUILD, use_rag=True, use_item_advice=True)

    if any(w in q for w in ("怎么打", "对线", "克制", "怕谁", "搭档", "连招", "对面有")):
        return IntentResult(INTENT_HERO_MATCHUP, use_rag=True)

    return IntentResult(INTENT_GENERAL_GUIDE, use_rag=True)
