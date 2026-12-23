"""离线质量闸门评测脚本（纯标准库，零云端费用）。

用法：
    python3 -m evals.run_all
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.m3guo import ai_kb
from adapters.m3guo.item_advisor import ROUTES, ItemAdvisor
from brain.rag_sqlite import StrategyKnowledgeBase

EVAL_DIR = Path(__file__).resolve().parent


def eval_star_heroes() -> tuple[int, int]:
    kb = ai_kb.load_ai_kb()
    stars = [n for n in (kb.get("heroes") or {}) if "*" in n]
    ok = sum(1 for n in stars if ai_kb.resolve_hero_name(n.replace("*", "")) == n)
    return ok, len(stars)


def eval_price_consistency() -> tuple[int, int]:
    items = ai_kb.load_ai_kb().get("items") or {}
    total = 0
    ok = 0
    for name, route in ROUTES.items():
        total += 1
        if name in items and int(items[name]["price"]) == route.cost:
            ok += 1
        for sn, sc in route.steps:
            total += 1
            if sn in items and int(items[sn]["price"]) == sc:
                ok += 1
    return ok, total


def eval_rag_golden() -> tuple[int, int, int]:
    data = json.loads((EVAL_DIR / "rag_golden_set.json").read_text(encoding="utf-8"))
    kb = StrategyKnowledgeBase(":memory:")
    passed = 0
    leaks = 0
    cases = data.get("cases") or []
    try:
        for c in cases:
            hits = kb.search_query("m3guo", c["query"], limit=2, mode="dt26")
            joined = " ".join(hits)
            must_any = c.get("must_contain_any") or []
            must_not = c.get("must_not_contain") or []
            bad = any(b in joined for b in must_not)
            if bad:
                leaks += 1
            good = (not must_any or any(m in joined for m in must_any)) and not bad
            if good:
                passed += 1
            else:
                print(f"  [RAG:FAIL] {c['query']} -> {joined[:120]}")
    finally:
        kb.close()
    return passed, len(cases), leaks


def eval_item_advisor() -> tuple[int, int]:
    data = json.loads((EVAL_DIR / "item_advisor_cases.json").read_text(encoding="utf-8"))
    az = ItemAdvisor()
    cases = data.get("cases") or []
    passed = 0
    for c in cases:
        res = az.advise(
            gold=int(c["gold"]),
            hero=str(c["hero"]),
            enemy_heroes=list(c.get("enemies") or []),
            kills=int(c.get("kills", 0)),
            deaths=int(c.get("deaths", 0)),
            assists=int(c.get("assists", 0)),
            match_time_sec=float(c.get("time", 0)),
            owned_items=list(c.get("owned") or []),
        )
        ok = True
        if "expect_target" in c and res.target_item != c["expect_target"]:
            ok = False
        if "expect_buy" in c and res.buy_item != c["expect_buy"]:
            ok = False
        if "forbid_buy" in c and res.buy_item == c["forbid_buy"]:
            ok = False
        if "expect_source" in c and res.extra.get("source") != c["expect_source"]:
            ok = False
        if "expect_affordable" in c and res.affordable != bool(c["expect_affordable"]):
            ok = False
        if ok:
            passed += 1
        else:
            print(f"  [ITEM:FAIL] {c['name']} -> buy={res.buy_item} target={res.target_item} afford={res.affordable}")
    return passed, len(cases)


def main() -> int:
    s_ok, s_tot = eval_star_heroes()
    p_ok, p_tot = eval_price_consistency()
    r_ok, r_tot, leaks = eval_rag_golden()
    i_ok, i_tot = eval_item_advisor()
    print("=== Game Coach AI Offline Eval ===")
    print(f"  梦*英雄归一化   : {s_ok}/{s_tot}")
    print(f"  DT26 价格一致性 : {p_ok}/{p_tot}")
    print(f"  RAG Top-2 命中  : {r_ok}/{r_tot} (跨模式污染: {leaks})")
    print(f"  出装黄金用例    : {i_ok}/{i_tot}")
    all_ok = (s_ok == s_tot) and (p_ok == p_tot) and (r_ok == r_tot) and (leaks == 0) and (i_ok == i_tot)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
