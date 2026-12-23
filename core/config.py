"""配置加载器。优先读取 config.yaml，其次 config.example.yaml。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.yaml_loader import load_yaml_file


@dataclass
class AppConfig:
    game: str = "m3guo"
    persona: str = "bro"
    vision: dict[str, Any] = field(default_factory=lambda: {"fast_fps": 2.5, "slow_interval_sec": 2.5, "roi_profile": "default", "capture_mode": "window", "window_title": "梦三国2", "monitor_index": 1})
    rules: dict[str, Any] = field(
        default_factory=lambda: {
            "gank_missing_sec": 8.0,
            "gank_cooldown_sec": 18.0,
            "boss_warn_before_sec": 30,
            "tower_min_enemy_dead": 2,
            "farm_cooldown_sec": 60.0,
            "lane_tip_cooldown_sec": 90.0,
        }
    )
    llm: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "base_url": "", "api_key": "", "model": "qwen-flash", "timeout_sec": 8.0})
    tts: dict[str, Any] = field(default_factory=lambda: {"backend": "console", "cache_dir": "voice/emergency_cache", "play_audio": False, "model": "qwen3-tts-flash", "p0_mode": "cache_first"})
    asr: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "base_url": "", "api_key": "", "model": "qwen3-asr-flash", "vad_threshold": 0.025, "min_speech_ms": 250, "trigger_mode": "ptt", "ptt_key": "F8"})
    ui_bridge: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "ws_url": "ws://127.0.0.1:12393/client-ws", "protocol_mode": "open_llm_vtuber", "reconnect_interval_sec": 10.0, "local_pet": True})
    performance: dict[str, Any] = field(
        default_factory=lambda: {
            "low_priority": True,
            "roi_capture": True,
            "idle_fps": 0.4,
            "draft_fps": 0.6,
            "release_draft_memory": True,
            "frame_diff_skip": True,
            "trim_memory_on_idle": True,
        }
    )
    storage: dict[str, Any] = field(default_factory=lambda: {"memory_db": "data/memory.db", "kb_db": "data/kb.db"})


def load_config(path: str | Path | None = None) -> AppConfig:
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    else:
        candidates.extend([Path("config.yaml"), Path("config.example.yaml")])

    raw: dict[str, Any] = {}
    for candidate in candidates:
        if candidate.exists():
            raw = load_yaml_file(candidate)
            break

    defaults = AppConfig()
    return AppConfig(
        game=str(raw.get("game", defaults.game)),
        persona=str(raw.get("persona", defaults.persona)),
        vision={**defaults.vision, **(raw.get("vision") or {})},
        rules={**defaults.rules, **(raw.get("rules") or {})},
        llm={**defaults.llm, **(raw.get("llm") or {})},
        tts={**defaults.tts, **(raw.get("tts") or {})},
        asr={**defaults.asr, **(raw.get("asr") or {})},
        ui_bridge={**defaults.ui_bridge, **(raw.get("ui_bridge") or {})},
        performance={**defaults.performance, **(raw.get("performance") or {})},
        storage={**defaults.storage, **(raw.get("storage") or {})},
    )
