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
            "talk_mode": "balanced",
            "enable_rune_alerts": True,
            "enable_stack_alerts": False,
            "combat_silence_enabled": True,
        }
    )
    llm: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "base_url": "", "api_key": "", "model": "qwen-flash", "timeout_sec": 8.0})
    tts: dict[str, Any] = field(default_factory=lambda: {"backend": "console", "cache_dir": "voice/emergency_cache", "play_audio": False, "model": "qwen3-tts-flash", "p0_mode": "cache_first", "emotion_prosody": True, "loudness_norm": True})
    asr: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "base_url": "", "api_key": "", "model": "qwen3-asr-flash", "vad_threshold": 0.025, "min_speech_ms": 250, "trigger_mode": "ptt", "ptt_key": "F8"})
    ui_bridge: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "ws_url": "ws://127.0.0.1:12393/client-ws", "protocol_mode": "open_llm_vtuber", "reconnect_interval_sec": 10.0, "local_pet": True, "in_game_view": "micro_hud", "hotkeys_enabled": True})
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
    gateway: dict[str, Any] = field(default_factory=lambda: {"enabled": False, "base_url": "", "update_manifest_url": ""})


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
        gateway={**defaults.gateway, **(raw.get("gateway") or {})},
    )


def merge_missing_defaults(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """补齐旧 config.yaml 中缺失的配置段和默认字段，保留用户已有值。"""
    src = dict(raw or {})
    defaults = AppConfig()
    out: dict[str, Any] = {
        "game": src.get("game", defaults.game),
        "persona": src.get("persona", defaults.persona),
    }
    for section in ("vision", "rules", "llm", "tts", "asr", "ui_bridge", "performance", "storage"):
        base = dict(getattr(defaults, section))
        cur = src.get(section)
        if isinstance(cur, dict):
            base.update(cur)
        out[section] = base
    return out


def _yaml_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        return "[" + ", ".join(_yaml_scalar(x) for x in val) + "]"
    s = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def dump_config_yaml(data: dict[str, Any]) -> str:
    """用纯标准库输出可被 yaml_loader 与 PyYAML 共同解析的配置文本。"""
    lines = ["# Game Coach AI 配置文件（本地敏感密钥请优先使用环境变量 DASHSCOPE_API_KEY）"]
    for key in ("game", "persona"):
        if key in data:
            lines.append(f"{key}: {_yaml_scalar(data[key])}")
    for section in ("vision", "rules", "llm", "tts", "asr", "ui_bridge", "performance", "storage"):
        sec_val = data.get(section)
        if isinstance(sec_val, dict):
            lines.append("")
            lines.append(f"{section}:")
            for k, v in sec_val.items():
                lines.append(f"  {k}: {_yaml_scalar(v)}")
    return "\n".join(lines) + "\n"


def save_config_updates(
    path: str | Path = "config.yaml",
    updates: dict[str, Any] | None = None,
) -> Path:
    """安全合并更新 config.yaml 并自动补齐缺失字段。"""
    cfg_path = Path(path)
    existing = load_yaml_file(cfg_path) if cfg_path.exists() else {}
    merged = merge_missing_defaults(existing)
    for k, v in (updates or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(dump_config_yaml(merged), encoding="utf-8")
    return cfg_path
