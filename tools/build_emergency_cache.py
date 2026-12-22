"""P0 紧急预警预录语音缓存生成工具。

使用免费 edge-tts 按 3 套人设批量预生成 P0 救命短句到 voice/emergency_cache/，
对局中触发防 Gank / 残血预警时直接秒播本地音频（< 0.5s，零 API 成本）。

用法：
    python3 tools/build_emergency_cache.py
    python3 tools/build_emergency_cache.py --persona bro
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.persona_manager import PersonaManager

# 与 PersonaOutput.cache_key 对应的固定救命短句（避免依赖动态占位符）
P0_FIXED_LINES: dict[str, dict[str, str]] = {
    "bro": {
        "gank_warning": "别压了兄弟！对面有人不见了，小心来抓你！",
        "gank_danger_near": "兄弟快退！旁边冒人了，别贪兵！",
        "low_hp_retreat": "残血了哥们，赶紧撤出来！",
    },
    "coach": {
        "gank_warning": "敌方消失超时，压线过深，立刻后撤防抓。",
        "gank_danger_near": "敌方靠近危险区，立即后撤。",
        "low_hp_retreat": "血量危险，退出交战区域回补。",
    },
    "companion": {
        "gank_warning": "小心小心！对面不见好久啦，别压太深咯！",
        "gank_danger_near": "呀！有人靠近啦，快往塔下跑呀！",
        "low_hp_retreat": "血量很低啦，快先撤出来补状态嘛！",
    },
}


async def generate_cache(cache_dir: Path, persona_filter: str | None = None) -> int:
    try:
        import edge_tts
    except ImportError as exc:
        raise SystemExit("缺少 edge-tts，请先安装：pip install -e '.[voice]'") from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    pm = PersonaManager()
    count = 0

    for pid in pm.available_ids():
        if persona_filter and pid != persona_filter:
            continue
        pm.switch(pid)
        voice_name = pm.current.voice
        lines = P0_FIXED_LINES.get(pid, {})
        for event_name, text in lines.items():
            out_path = cache_dir / f"{pid}_{event_name}.mp3"
            communicate = edge_tts.Communicate(text, voice_name)
            await communicate.save(str(out_path))
            print(f"[OK] {out_path.name} ({voice_name}) -> {text}")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="批量预生成 P0 紧急预警本地语音缓存")
    parser.add_argument("--cache-dir", default=str(ROOT / "voice" / "emergency_cache"), help="缓存输出目录")
    parser.add_argument("--persona", choices=["bro", "coach", "companion"], default=None, help="仅生成指定人设")
    args = parser.parse_args()

    total = asyncio.run(generate_cache(Path(args.cache_dir), args.persona))
    print(f"完成，共生成 {total} 条 P0 预录语音。")


if __name__ == "__main__":
    main()
