"""静态配置与攻略库轻量热更新校验器（纯标准库，零依赖）。

用途：
- 启动时拉取远端 `manifest.json`，仅对 sha256 变化的 JSON 数据文件增量更新；
- 校验失败或断网时无缝保留本地内置版本，确保版本补丁更新无需重发安装包。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import urllib.request

ALLOWED_RELATIVE_TARGETS = {
    "boss_schedule.json": "adapters/m3guo/boss_schedule.json",
    "item_recipes.json": "adapters/m3guo/item_recipes.json",
    "matchup_guides.json": "adapters/m3guo/matchup_guides.json",
    "draft_layouts.json": "adapters/m3guo/draft_layouts.json",
    "dt26_official_guides.json": "adapters/m3guo/ai_kb/dt26_official_guides.json",
    "m3_ai_kb.json": "adapters/m3guo/ai_kb/m3_ai_kb.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_manifest_updates(
    manifest: dict[str, Any],
    *,
    root: str | Path = ".",
    timeout_sec: float = 10.0,
) -> list[str]:
    """根据 manifest 字典校验并原子更新允许清单内的 JSON 文件，返回已更新文件名列表。"""
    base = Path(root)
    files = manifest.get("files") or {}
    if not isinstance(files, dict):
        return []
    updated: list[str] = []
    for key, meta in files.items():
        rel_dest = ALLOWED_RELATIVE_TARGETS.get(str(key))
        if not rel_dest or not isinstance(meta, dict):
            continue
        expected_sha = str(meta.get("sha256") or "").strip().lower()
        url = str(meta.get("url") or "").strip()
        if not expected_sha or not url.startswith("https://"):
            continue
        dest = base / rel_dest
        if dest.exists() and sha256_file(dest).lower() == expected_sha:
            continue
        try:
            with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
                raw = resp.read()
            actual_sha = hashlib.sha256(raw).hexdigest().lower()
            if actual_sha != expected_sha:
                continue
            # 确认是合法 JSON 后再原子落盘
            json.loads(raw.decode("utf-8"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(raw)
            tmp.replace(dest)
            updated.append(str(key))
        except Exception:
            continue
    return updated


def check_remote_updates(manifest_url: str, *, root: str | Path = ".", timeout_sec: float = 8.0) -> list[str]:
    url = str(manifest_url or "").strip()
    if not url.startswith("https://"):
        return []
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
        if not isinstance(manifest, dict):
            return []
        return apply_manifest_updates(manifest, root=root, timeout_sec=timeout_sec)
    except Exception:
        return []
