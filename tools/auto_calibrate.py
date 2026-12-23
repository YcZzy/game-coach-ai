"""《梦三国 2》首帧 VLM 自动标定工具（纯标准库 HTTP 直连 qwen3-vl-plus）。

解决「分辨率不同（1080p/2K/4K/窗口化）+ UI 模式不同（革新模式/怀旧模式）」导致坐标写死失效的问题：
1. 首次进入某模式+分辨率时，仅需 1 张对局截图，调用 1 次百炼 qwen3-vl-plus 自动识别 UI 模式与核心区域比例坐标；
2. 结果自动按 `{ui_mode}_{width}x{height}` 缓存写入 `adapters/m3guo/roi_profiles.json`；
3. 后续对局直接 0 成本毫秒级命中缓存，不再重复调用视觉大模型！

用法：
    python3 tools/auto_calibrate.py --image data/frame.png --resolution 1920x1080
    python3 tools/auto_calibrate.py --image data/frame.png --profile-key innovation_1920x1080
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
import re
import sys
from typing import Any
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.m3guo.capture import DEFAULT_PROFILE_PATH, save_roi_profile
from core.config import load_config

REQUIRED_REGIONS = ("minimap", "clock", "kda", "gold", "hp_bar", "enemy_alive")

_CALIBRATE_PROMPT = """你是一个游戏 UI 区域定位助手。请分析这张《梦三国 2》对局截图，输出严格的 JSON（不要 Markdown 代码块、不要多余解释）：
{
  "ui_mode": "革新模式 或 怀旧模式 或 unknown",
  "regions": {
    "minimap": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
    "clock": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
    "kda": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
    "gold": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
    "hp_bar": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
    "enemy_alive": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
  }
}
说明：
- 所有坐标必须是相对于整张截图宽高的 0~1 小数（x=左上角横坐标比例, y=左上角纵坐标比例, w=宽度比例, h=高度比例）。
- minimap=小地图，clock=顶部对局时间，kda=个人击杀/死亡/助攻数字，gold=当前金钱，hp_bar=自身血条，enemy_alive=顶部敌方头像/存活状态栏。
- 若某个区域被遮挡或无法确定，请将 w 和 h 设为 0。"""


def clamp_region(raw: dict[str, Any]) -> dict[str, float] | None:
    """校验并裁剪归一化坐标到合法 [0, 1] 范围内。"""
    try:
        x = float(raw.get("x", 0.0))
        y = float(raw.get("y", 0.0))
        w = float(raw.get("w", 0.0))
        h = float(raw.get("h", 0.0))
    except (TypeError, ValueError):
        return None
    if w <= 0.0 or h <= 0.0:
        return None
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))
    if w <= 0.005 or h <= 0.005:
        return None
    return {"x": round(x, 4), "y": round(y, 4), "w": round(w, 4), "h": round(h, 4)}


def parse_vlm_calibration_json(text: str) -> tuple[str, dict[str, dict[str, float]]]:
    """从 VLM 输出文本中安全提取 ui_mode 与合法归一化 ROI 区域。"""
    cleaned = text.strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        raise ValueError(f"未在 VLM 返回中找到 JSON: {cleaned[:200]}")
    data = json.loads(m.group(0))
    ui_mode = str(data.get("ui_mode") or "unknown").strip()
    raw_regions = data.get("regions") or {}
    regions: dict[str, dict[str, float]] = {}
    for key in REQUIRED_REGIONS:
        if key in raw_regions and isinstance(raw_regions[key], dict):
            valid = clamp_region(raw_regions[key])
            if valid is not None:
                if key == "hp_bar" and ("fill_x0" not in valid or "fill_x1" not in valid):
                    # 预留约 1% 边框内缩，确保 ROI-only 快通道直接可用
                    inset = min(0.005, valid["w"] * 0.02)
                    valid["fill_x0"] = round(valid["x"] + inset, 4)
                    valid["fill_x1"] = round(valid["x"] + valid["w"] - inset, 4)
                regions[key] = valid
    return ui_mode, regions


def normalize_profile_key(ui_mode: str, resolution: str) -> str:
    mode_slug = "innovation" if "革新" in ui_mode else ("classic" if "怀旧" in ui_mode else "custom")
    res_slug = re.sub(r"[^0-9xX]", "", resolution).lower() or "unknown"
    return f"{mode_slug}_{res_slug}"


def call_vlm_calibrate(
    image_path: Path,
    api_key: str,
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    model: str = "qwen3-vl-plus",
    timeout_sec: float = 25.0,
) -> tuple[str, dict[str, dict[str, float]]]:
    """使用纯标准库 urllib 调用百炼 qwen3-vl-plus 分析首帧 UI 坐标。"""
    if not api_key:
        raise RuntimeError("未配置 DASHSCOPE_API_KEY / llm.api_key")
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": _CALIBRATE_PROMPT},
                    ],
                }
            ],
            "max_tokens": 500,
            "temperature": 0.1,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    return parse_vlm_calibration_json(content)


def resolve_api_key(cfg: Any, env: dict[str, str] | None = None) -> str:
    """优先使用配置里的 llm.api_key，留空时回退到 DASHSCOPE_API_KEY 环境变量。"""
    env_map = os.environ if env is None else env
    return str(cfg.llm.get("api_key") or env_map.get("DASHSCOPE_API_KEY") or "").strip()


def auto_calibrate_image(
    image_path: str | Path,
    resolution: str = "1920x1080",
    profile_key: str | None = None,
    profile_path: Path | None = None,
    model: str = "qwen3-vl-plus",
) -> tuple[str, str, dict[str, dict[str, float]]]:
    cfg = load_config()
    api_key = resolve_api_key(cfg)
    base_url = str(cfg.llm.get("base_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1")
    if not base_url:
        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"找不到截图文件: {img_path}")

    ui_mode, regions = call_vlm_calibrate(img_path, api_key=api_key, base_url=base_url, model=model)
    key = profile_key or normalize_profile_key(ui_mode, resolution)
    save_roi_profile(
        profile_name=key,
        regions=regions,
        description=f"VLM ({model}) 自动标定 | 模式={ui_mode} | 分辨率={resolution}",
        path=profile_path or DEFAULT_PROFILE_PATH,
    )
    return key, ui_mode, regions


def auto_calibrate_live_frame(
    frame: Any,
    *,
    resolution: str | None = None,
    profile_path: Path | None = None,
    model: str = "qwen3-vl-plus",
) -> tuple[str, str, dict[str, dict[str, float]]]:
    """从实时 BGR 内存帧直接完成首帧 VLM 自动标定并缓存（供 live 模式无感调用）。"""
    import tempfile

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("实时帧自动标定需要安装 opencv-python") from exc
    h, w = frame.shape[:2]
    res = resolution or f"{w}x{h}"
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cv2.imwrite(str(tmp_path), frame)
        return auto_calibrate_image(tmp_path, resolution=res, profile_path=profile_path, model=model)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="《梦三国 2》首帧 VLM 自动标定工具（革新/怀旧/任意分辨率）")
    parser.add_argument("--image", required=True, help="对局截图路径")
    parser.add_argument("--resolution", default="1920x1080", help="截图分辨率，如 1920x1080 / 2560x1440")
    parser.add_argument("--profile-key", default=None, help="自定义缓存键（默认自动生成 模式_分辨率）")
    parser.add_argument("--model", default="qwen3-vl-plus", help="视觉模型名（默认 qwen3-vl-plus）")
    args = parser.parse_args()

    key, ui_mode, regions = auto_calibrate_image(
        image_path=args.image,
        resolution=args.resolution,
        profile_key=args.profile_key,
        model=args.model,
    )
    print(f"[OK] 识别模式: {ui_mode} | 缓存键: {key} | 标定区域数: {len(regions)}")
    print(json.dumps(regions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
