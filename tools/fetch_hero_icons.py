"""从《梦三国 2》官网拉取全量英雄头像，供小地图敌方英雄识别做模板匹配。

数据来源（公开静态资源）：
- 英雄列表数据：https://www.m3guo.com/v2/js/herolist.js
- 英雄头像：https://static.m3guo.com/m3guo/v2/images/heros/avatar/<HERO_ID>.jpg

用法：
    python tools/fetch_hero_icons.py            # 增量下载缺失头像
    python tools/fetch_hero_icons.py --force    # 强制重新下载
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "adapters" / "m3guo" / "hero_icons"
MANIFEST = ROOT / "adapters" / "m3guo" / "hero_icons.json"
LIST_URL = "https://www.m3guo.com/v2/js/herolist.js"
AVATAR_URL = "https://static.m3guo.com/m3guo/v2/images/heros/avatar/{hero_id}.jpg"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.m3guo.com/"}


def _http_get(url: str, retries: int = 3, timeout: float = 15.0) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # 网络抖动时短退避重试
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"下载失败 {url}: {last_err}")


def fetch_hero_list() -> list[dict[str, str]]:
    """解析官网 herolist.js，返回 [{id, name, nation}]。"""
    raw = _http_get(LIST_URL).decode("utf-8", errors="ignore").lstrip("\ufeff")
    m = re.search(r"var\s+herolstData\s*=\s*(\{.*\})\s*;?\s*$", raw, re.S)
    if not m:
        raise RuntimeError("未能在 herolist.js 中解析到 herolstData")
    data = json.loads(m.group(1))
    heroes: list[dict[str, str]] = []
    for nation, items in data.items():
        for item in items:
            for hero_id, info in item.items():
                heroes.append(
                    {
                        "id": str(hero_id),
                        "name": str(info.get("UHeroName", "")).strip(),
                        "nation": str(info.get("UNationType", nation)).strip(),
                    }
                )
    return heroes


def fetch_all(out_dir: Path = OUT_DIR, manifest: Path = MANIFEST, force: bool = False) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    heroes = fetch_hero_list()
    downloaded = 0
    for idx, hero in enumerate(heroes, 1):
        path = out_dir / f"{hero['id']}.jpg"
        if path.exists() and not force and path.stat().st_size > 1000:
            continue
        raw = _http_get(AVATAR_URL.format(hero_id=hero["id"]))
        # 部分英雄官网返回的是 PNG 数据（尽管 URL 是 .jpg），OpenCV 按内容识别格式，直接落盘即可
        if len(raw) < 500 or raw[:2] != b"\xff\xd8" and raw[:8] != b"\x89PNG\r\n\x1a\n":
            print(f"[WARN] {hero['id']} {hero['name']} 返回内容不是有效图片，跳过")
            continue
        path.write_bytes(raw)
        downloaded += 1
        print(f"[{idx:03d}/{len(heroes)}] {hero['id']:>5s} {hero['name']} ({len(raw)} bytes)")
    manifest.write_text(
        json.dumps(
            {
                "source": LIST_URL,
                "count": len(heroes),
                "heroes": heroes,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="下载《梦三国2》官网全量英雄头像模板")
    parser.add_argument("--force", action="store_true", help="强制重新下载已有头像")
    args = parser.parse_args()
    n = fetch_all(force=args.force)
    print(f"完成：新下载 {n} 张头像，目录 {OUT_DIR}")


if __name__ == "__main__":
    main()
