"""轻量决策黑盒日志（纯标准库滚动 JSONL，零敏感信息）。

记录每次规则触发 / 冷却丢弃 / 静音过滤 / P0 打断 / 播报耗时，
方便内测玩家一键导出排查“为什么刚才没报/误报了”。
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import threading
import time
from typing import Any

_SENSITIVE_KEYS = ("api_key", "apikey", "token", "secret", "password", "authorization")


def _sanitize_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not meta:
        return {}
    out: dict[str, Any] = {}
    for k, v in meta.items():
        kl = str(k).lower()
        if any(s in kl for s in _SENSITIVE_KEYS):
            out[str(k)] = "***"
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[str(k)] = v[:200] if isinstance(v, str) else v
        elif isinstance(v, list):
            out[str(k)] = [str(x)[:60] for x in v[:8]]
        else:
            out[str(k)] = str(v)[:120]
    return out


class DecisionLogger:
    """线程安全的滚动 JSONL 决策日志（默认保留最近 3 个文件）。"""

    def __init__(
        self,
        log_dir: str | Path = "data/logs",
        *,
        enabled: bool = True,
        max_files: int = 3,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.enabled = bool(enabled)
        self.max_files = max(1, int(max_files))
        self._lock = threading.Lock()
        self._current_path: Path | None = None
        self.count = 0

    def _ensure_file(self) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        day = datetime.now().strftime("%Y%m%d")
        path = self.log_dir / f"decisions_{day}.jsonl"
        return path

    def _prune(self) -> None:
        try:
            files = sorted(self.log_dir.glob("decisions_*.jsonl"), key=lambda p: p.name)
            for stale in files[: -self.max_files] if len(files) > self.max_files else []:
                stale.unlink(missing_ok=True)
        except OSError:
            pass

    def log(
        self,
        event: str,
        *,
        priority: int | None = None,
        accepted: bool = True,
        reason: str = "ok",
        latency_ms: float | None = None,
        meta: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> None:
        if not self.enabled:
            return
        entry: dict[str, Any] = {
            "ts": round(time.time() if now is None else float(now), 3),
            "event": str(event),
            "accepted": bool(accepted),
            "reason": str(reason),
        }
        if priority is not None:
            entry["priority"] = int(priority)
        if latency_ms is not None:
            entry["latency_ms"] = round(float(latency_ms), 2)
        clean_meta = _sanitize_meta(meta)
        if clean_meta:
            entry["meta"] = clean_meta
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._lock:
            try:
                path = self._ensure_file()
                is_new = self._current_path != path
                with path.open("a", encoding="utf-8") as f:
                    f.write(line)
                if is_new:
                    self._current_path = path
                    self._prune()
                self.count += 1
            except OSError:
                pass
