"""可视化 ROI 标定工具（分辨率自适应）。

用法：
    python3 tools/roi_calibrator.py --image m3guo_frame.png --profile 1920x1080

按顺序用鼠标框选每个区域（Enter/Space 确认，C 跳过），
工具会自动按图像宽高百分比保存到 adapters/m3guo/roi_profiles.json。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_REGIONS = [
    ("minimap", "小地图区域"),
    ("clock", "游戏时钟 (MM:SS)"),
    ("kda", "KDA 区域"),
    ("gold", "当前金钱"),
    ("hp_bar", "自身血条"),
    ("enemy_alive", "顶部敌方头像/存活区"),
]

PROFILE_PATH = Path(__file__).resolve().parent.parent / "adapters" / "m3guo" / "roi_profiles.json"


def calibrate(image_path: str, profile_name: str) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("缺少 opencv-python，请先安装：pip install -e '.[vision]'") from exc

    img = cv2.imread(image_path)
    if img is None:
        raise SystemExit(f"无法读取图片: {image_path}")

    h, w = img.shape[:2]
    results: dict[str, dict[str, float]] = {}

    for key, label in DEFAULT_REGIONS:
        title = f"Select [{key}] - {label} (Enter=OK, C=Skip)"
        x, y, rw, rh = cv2.selectROI(title, img, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow(title)
        if rw > 0 and rh > 0:
            results[key] = {
                "x": round(x / w, 4),
                "y": round(y / h, 4),
                "w": round(rw / w, 4),
                "h": round(rh / h, 4),
            }
            print(f"[OK] {key}: {results[key]}")
        else:
            print(f"[SKIP] {key}")

    if not results:
        print("未保存任何区域。")
        return

    data = {}
    if PROFILE_PATH.exists():
        with PROFILE_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)

    data[profile_name] = {
        "description": f"由 roi_calibrator.py 基于 {w}x{h} 截图生成",
        "regions": results,
    }
    with PROFILE_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已保存到: {PROFILE_PATH} (profile={profile_name})")


def main() -> None:
    parser = argparse.ArgumentParser(description="梦三国 ROI 相对比例标定工具")
    parser.add_argument("--image", required=True, help="游戏截图路径")
    parser.add_argument("--profile", default="default", help="保存的配置名，例如 1920x1080")
    args = parser.parse_args()
    calibrate(args.image, args.profile)


if __name__ == "__main__":
    main()
