"""抓取《梦三国2》梦三百科·AI 智能资料库（https://game.m3guo.com/ ）的公开数据。

数据来源（全部为站点公开静态 JSON，无需登录）：
  https://api-m3assistant.17m3.com/data/hero.json                 145 英雄基础信息/定位/能力值
  https://api-m3assistant.17m3.com/data/hero_hot.json             每日英雄热度榜 Top20
  https://api-m3assistant.17m3.com/data/items.json                装备（价格/描述，按地图）
  https://api-m3assistant.17m3.com/data/atlas/{heroId}.json       单英雄：技能、加点、关系、各分路推荐出装
  https://api-m3assistant.17m3.com/data/recommend-maps.json       各版本/地图攻略摘要
  https://api-m3assistant.17m3.com/data/recommend-strategies.json

用法：
  python tools/fetch_m3_ai_kb.py            # 增量抓取并重建 m3_ai_kb.json
  python tools/fetch_m3_ai_kb.py --force    # 忽略本地缓存重新下载全部
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = "https://api-m3assistant.17m3.com/data"
OUT_DIR = Path(__file__).resolve().parent.parent / "adapters" / "m3guo" / "ai_kb"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Referer": "https://game.m3guo.com/",
}
# 运行时只保留娱乐*三国无双（DT26）的推荐出装与装备，其余地图仅存 raw
KEEP_MAPS = ("DT26",)


def _fetch_json(rel: str, dest: Path, force: bool, retries: int = 3) -> dict:
    if dest.exists() and not force and dest.stat().st_size > 2:
        return json.loads(dest.read_text(encoding="utf-8-sig"))
    url = f"{BASE}/{rel}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            data = json.loads(raw.decode("utf-8-sig"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"下载失败 {url}: {last}")


def _fetch_remote(rel: str, retries: int = 3) -> dict:
    """直接下载并解析 JSON（不落盘，用于 145 个英雄 atlas 的临时数据）。"""
    url = f"{BASE}/{rel}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"下载失败 {url}: {last}")


def _fetch_remote(rel: str, retries: int = 3) -> dict:
    """直接下载并解析 JSON（不落盘，用于 145 个英雄 atlas 的临时数据）。"""
    url = f"{BASE}/{rel}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"下载失败 {url}: {last}")


def _fetch_one_atlas(hero_id: str) -> tuple[str, dict | None]:
    try:
        data = _fetch_remote(f"atlas/{hero_id}.json")
        return hero_id, data if isinstance(data, dict) and data.get("hero") else None
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] atlas {hero_id} 失败: {exc}")
        return hero_id, None


def _slim_atlas(data: dict) -> dict:
    """压缩单英雄 atlas，只保留选人/出装/问答用得到的字段。"""
    hero = data.get("hero") or {}
    skills = hero.get("skills") or {}
    builds: dict[str, dict[str, list[dict]]] = {}
    for map_id in KEEP_MAPS:
        lanes = (data.get("recommendedItems") or {}).get(map_id) or {}
        for lane, rows in lanes.items():
            out = []
            for row in rows or []:
                items = []
                for i in range(1, 13):
                    name = row.get(f"equipName{i}")
                    if name:
                        items.append(str(name))
                if items:
                    out.append(
                        {
                            "outfit": row.get("outfitName") or "",
                            "flow": row.get("flowType") or "",
                            "damage": row.get("damageType") or "",
                            "rank": row.get("recommendRank") or 0,
                            "use_cnt": row.get("outfitUseCnt") or 0,
                            "score": row.get("playerRankScore") or 0,
                            "items": items,
                        }
                    )
            if out:
                builds.setdefault(map_id, {})[lane] = out
    return {
        "heroId": hero.get("heroId") or "",
        "name": hero.get("name") or "",
        "positions": hero.get("positions") or [],
        "heroType": hero.get("heroType") or "",
        "difficulty": hero.get("difficulty") or 0,
        "country": hero.get("country") or "",
        "wuLi": hero.get("wuLi") or 0,
        "shengCun": hero.get("shengCun") or 0,
        "faShu": hero.get("faShu") or 0,
        "skill_order": skills.get("suggest") or "",
        "skills": [
            {
                "key": s.get("key") or "",
                "name": s.get("skillName") or "",
                "type": s.get("skillType") or "",
                "cd": s.get("cd") or "",
                "cost": s.get("cost") or "",
                "desc": s.get("description") or "",
                "learn": s.get("learnDesc") or "",
            }
            for s in (skills.get("list") or [])
        ],
        "builds": builds,
    }


def build_compact(atlas_map: dict[str, dict] | None = None) -> dict:
    hero_raw = json.loads((OUT_DIR / "hero.json").read_text(encoding="utf-8-sig"))
    hot_raw = json.loads((OUT_DIR / "hero_hot.json").read_text(encoding="utf-8-sig"))
    items_raw = json.loads((OUT_DIR / "items.json").read_text(encoding="utf-8-sig"))

    atlas_map = atlas_map or {}
    heroes: dict[str, dict] = {}
    atlas_ok = 0
    for base in hero_raw.get("heroes") or []:
        hid = base.get("heroId") or ""
        slim: dict = {
            "heroId": hid,
            "name": base.get("name") or "",
            "positions": base.get("positions") or [],
            "heroType": base.get("heroType") or "",
            "difficulty": base.get("difficulty") or 0,
            "country": base.get("country") or "",
            "wuLi": base.get("wuLi") or 0,
            "shengCun": base.get("shengCun") or 0,
            "faShu": base.get("faShu") or 0,
            "skill_order": "",
            "skills": [],
            "builds": {},
        }
        atlas = atlas_map.get(hid)
        if atlas:
            try:
                full = _slim_atlas(atlas)
                for k in ("skill_order", "skills", "builds"):
                    slim[k] = full[k]
                atlas_ok += 1
            except Exception as exc:  # noqa: BLE001
                print(f"  [WARN] atlas {hid} 解析失败: {exc}")
        if slim["name"]:
            heroes[slim["name"]] = slim

    hot = []
    for row in hot_raw.get("list") or []:
        hot.append(
            {
                "heroId": row.get("HeroId") or "",
                "name": row.get("Name") or "",
                "hot": row.get("Hot") or 0,
                "date": row.get("Date") or "",
                "positions": row.get("Position") or [],
                "heroType": row.get("HeroType") or "",
            }
        )

    maps = {m.get("MapId"): m.get("MapName") for m in items_raw.get("maps") or []}
    items: dict[str, dict] = {}
    for row in items_raw.get("items") or []:
        if row.get("mapId") in KEEP_MAPS and row.get("Name"):
            items[row["Name"]] = {
                "price": row.get("Price") or 0,
                "positions": row.get("positions") or [],
                "desc": row.get("ItemDesc") or "",
            }

    compact = {
        "source": "https://game.m3guo.com/ 梦三百科·AI智能资料库",
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hot_date": (hot[0]["date"] if hot else ""),
        "maps": maps,
        "hot": hot,
        "heroes": heroes,
        "items": items,
    }
    out = OUT_DIR / "m3_ai_kb.json"
    out.write_text(json.dumps(compact, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"完成：英雄 {len(heroes)}（atlas {atlas_ok}）、热度 {len(hot)}、"
        f"DT26 装备 {len(items)} → {out}（{out.stat().st_size // 1024} KB）"
    )
    return compact


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="忽略缓存重新下载")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hero_raw = _fetch_json("hero.json", OUT_DIR / "hero.json", args.force)
    _fetch_json("hero_hot.json", OUT_DIR / "hero_hot.json", args.force)
    _fetch_json("items.json", OUT_DIR / "items.json", args.force)
    _fetch_json("recommend-maps.json", OUT_DIR / "recommend-maps.json", args.force)
    _fetch_json("recommend-strategies.json", OUT_DIR / "recommend-strategies.json", args.force)

    hero_ids = [h["heroId"] for h in hero_raw.get("heroes") or [] if h.get("heroId")]
    atlas_map: dict[str, dict] = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for hid, atlas in pool.map(_fetch_one_atlas, hero_ids):
            if atlas:
                atlas_map[hid] = atlas
            else:
                print(f"  [WARN] {hid} atlas 无数据")
    print(f"atlas 抓取：{len(atlas_map)}/{len(hero_ids)}")
    build_compact(atlas_map)


if __name__ == "__main__":
    main()
