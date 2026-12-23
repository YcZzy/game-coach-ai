"""首次启动体检与就绪检查（纯 Python 标准库，零依赖）。

帮助推广用户快速定位常见问题：
- 配置文件缺失或缺少新增配置段（如 asr / performance / ui_bridge）
- ROI 仍停留在 default（未切换到已标定分辨率配置）
- API Key 未配置（脱敏提示，绝不回显密钥内容）
- 可选视觉/语音依赖缺失
- 官网英雄头像模板库或 P0 预录语音缓存未生成
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

from core.config import AppConfig, load_config
from core.yaml_loader import load_yaml_file

_REQUIRED_SECTIONS = ("vision", "rules", "llm", "tts", "asr", "ui_bridge", "performance", "storage")


@dataclass(slots=True)
class CheckItem:
    name: str
    status: str  # ok | warn | missing
    detail: str
    fix: str = ""


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def run_readiness_check(root: str | Path = ".", cfg: AppConfig | None = None) -> list[CheckItem]:
    base = Path(root)
    config = cfg or load_config()
    items: list[CheckItem] = []

    # 1. Python 版本
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 10):
        items.append(CheckItem("Python", "ok", f"{ver}"))
    else:
        items.append(CheckItem("Python", "missing", f"{ver}（需要 >= 3.10）", "升级到 Python 3.10+"))

    # 2. 配置文件完整性
    cfg_file = base / "config.yaml"
    if not cfg_file.exists():
        items.append(
            CheckItem(
                "config.yaml",
                "warn",
                "未找到本地 config.yaml，当前回退使用模板/默认值",
                "cp config.example.yaml config.yaml（Windows 用 copy）",
            )
        )
    else:
        raw = load_yaml_file(cfg_file)
        missing_secs = [s for s in _REQUIRED_SECTIONS if s not in raw]
        if missing_secs:
            items.append(
                CheckItem(
                    "config.yaml",
                    "warn",
                    f"缺少配置段：{', '.join(missing_secs)}（将使用代码默认值）",
                    "对照 config.example.yaml 补齐缺失字段",
                )
            )
        else:
            items.append(CheckItem("config.yaml", "ok", "配置段完整"))
        # 安全提示：本地文件里若写了明文密钥，建议改用环境变量
        llm_raw = raw.get("llm") or {}
        if isinstance(llm_raw, dict) and str(llm_raw.get("api_key") or "").strip():
            items.append(
                CheckItem(
                    "密钥管理",
                    "warn",
                    "config.yaml 中存在明文 api_key（分享配置或截图时注意脱敏）",
                    "建议改用环境变量 DASHSCOPE_API_KEY 并留空 llm.api_key",
                )
            )

    # 3. 云端 API Key（仅检测是否存在，绝不输出原文）
    env_key = bool(os.environ.get("DASHSCOPE_API_KEY", "").strip())
    cfg_key = bool(str(config.llm.get("api_key") or config.tts.get("api_key") or "").strip())
    if env_key or cfg_key:
        src = "环境变量 DASHSCOPE_API_KEY" if env_key else "config.yaml"
        items.append(CheckItem("云端 API Key", "ok", f"已就绪（来源：{src}）"))
    else:
        items.append(
            CheckItem(
                "云端 API Key",
                "warn",
                "未配置（当前仅使用离线模板/文字模式）",
                "设置环境变量 DASHSCOPE_API_KEY 启用 LLM/TTS/ASR",
            )
        )

    # 4. ROI 标定配置
    roi_profile = str(config.vision.get("roi_profile", "default"))
    roi_path = base / "adapters" / "m3guo" / "roi_profiles.json"
    available_profiles: list[str] = []
    if roi_path.exists():
        import json

        try:
            data = json.loads(roi_path.read_text(encoding="utf-8"))
            available_profiles = [k for k in data.keys() if k != "default"]
        except Exception:
            available_profiles = []
    if roi_profile == "default" and available_profiles:
        items.append(
            CheckItem(
                "ROI 标定",
                "warn",
                f"当前使用 default 粗略比例（已有实机标定：{', '.join(available_profiles)}）",
                f"把 vision.roi_profile 改为 {available_profiles[0]} 或运行 tools/auto_calibrate.py",
            )
        )
    else:
        items.append(CheckItem("ROI 标定", "ok", f"使用配置：{roi_profile}"))

    # 5. 视觉依赖（仅 live/回放需要）
    vision_mods = {
        "mss": _has_module("mss"),
        "numpy": _has_module("numpy"),
        "cv2": _has_module("cv2"),
        "ocr": _has_module("rapidocr_onnxruntime") or _has_module("rapidocr"),
    }
    miss_v = [k for k, ok in vision_mods.items() if not ok]
    if not miss_v:
        items.append(CheckItem("视觉依赖", "ok", "mss/numpy/cv2/OCR 已安装"))
    else:
        items.append(
            CheckItem(
                "视觉依赖",
                "warn",
                f"缺失：{', '.join(miss_v)}（仅实时抓屏模式需要）",
                'pip install -e ".[vision]"',
            )
        )

    # 6. 语音/桥接可选依赖
    win_miss = [m for m in ("sounddevice", "websockets") if not _has_module(m)]
    if not win_miss:
        items.append(CheckItem("语音/桥接依赖", "ok", "sounddevice/websockets 已安装"))
    else:
        items.append(
            CheckItem(
                "语音/桥接依赖",
                "warn",
                f"缺失：{', '.join(win_miss)}（麦克风/Live2D 桌宠桥接需要）",
                'pip install -e ".[windows]"',
            )
        )

    # 7. 官方 AI 资料库
    ai_kb_file = base / "adapters" / "m3guo" / "ai_kb" / "m3_ai_kb.json"
    if ai_kb_file.exists():
        items.append(CheckItem("官方 AI 资料库", "ok", f"已就绪（{ai_kb_file.stat().st_size // 1024} KB）"))
    else:
        items.append(
            CheckItem(
                "官方 AI 资料库",
                "missing",
                "缺少 m3_ai_kb.json",
                "python3 tools/fetch_m3_ai_kb.py",
            )
        )

    # 8. 官网英雄头像模板库
    icon_dir = base / "adapters" / "m3guo" / "hero_icons"
    icon_count = len(list(icon_dir.glob("*.jpg"))) + len(list(icon_dir.glob("*.png"))) if icon_dir.exists() else 0
    if icon_count >= 100:
        items.append(CheckItem("英雄头像库", "ok", f"{icon_count} 张模板"))
    elif icon_count > 0:
        items.append(CheckItem("英雄头像库", "warn", f"仅 {icon_count} 张模板（部分英雄会回退“对面N号”）", "python3 tools/fetch_hero_icons.py"))
    else:
        items.append(
            CheckItem(
                "英雄头像库",
                "warn",
                "尚未下载（缺失时小地图只报“对面N号”且选人无法识别头像）",
                "python3 tools/fetch_hero_icons.py",
            )
        )

    # 9. P0 紧急预警缓存
    cache_dir = base / str(config.tts.get("cache_dir") or "voice/emergency_cache")
    wav_files = [p for p in cache_dir.glob("*.wav") if not p.name.startswith("_")] if cache_dir.exists() else []
    has_chime = (cache_dir / "_alert_chime.wav").exists() if cache_dir.exists() else False
    if len(wav_files) >= 9 and has_chime:
        items.append(CheckItem("P0 语音缓存", "ok", f"{len(wav_files)} 条预录 + 提示音已就绪"))
    elif wav_files:
        hint = "python3 tools/build_emergency_cache.py --chime-only" if not has_chime else "python3 tools/build_emergency_cache.py"
        items.append(
            CheckItem(
                "P0 语音缓存",
                "warn",
                f"{len(wav_files)} 条预录，提示音={'有' if has_chime else '无'}",
                hint,
            )
        )
    else:
        items.append(
            CheckItem(
                "P0 语音缓存",
                "warn",
                "未生成（P0 预警将无法零延迟播放）",
                "python3 tools/build_emergency_cache.py",
            )
        )

    return items


def format_readiness_report(items: list[CheckItem]) -> str:
    marks = {"ok": "[OK]", "warn": "[WARN]", "missing": "[MISS]"}
    lines = ["=== Game Coach AI 环境与推广就绪体检 ==="]
    for it in items:
        mark = marks.get(it.status, "[INFO]")
        line = f"{mark:6s} {it.name}: {it.detail}"
        if it.fix and it.status != "ok":
            line += f"\n       修复：{it.fix}"
        lines.append(line)
    ok_n = sum(1 for i in items if i.status == "ok")
    warn_n = sum(1 for i in items if i.status == "warn")
    miss_n = sum(1 for i in items if i.status == "missing")
    lines.append(f"汇总：{ok_n} 项就绪 | {warn_n} 项待优化 | {miss_n} 项缺失")
    return "\n".join(lines)


def format_compact_hints(items: list[CheckItem], max_items: int = 3) -> list[str]:
    hints: list[str] = []
    for it in items:
        if it.status in {"warn", "missing"} and it.name not in {"密钥管理", "语音/桥接依赖"}:
            msg = f"[SETUP:HINT] {it.name}: {it.detail}"
            if it.fix:
                msg += f"（{it.fix}）"
            hints.append(msg)
            if len(hints) >= max_items:
                break
    return hints
