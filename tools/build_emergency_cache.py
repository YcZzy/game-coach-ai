"""P0 紧急预警预录语音缓存生成工具（纯标准库直连 qwen3-tts-flash HTTP API）。

按 3 套人设批量预生成 P0 救命短句到 voice/emergency_cache/，
对局中触发防 Gank / 残血预警时直接秒播本地音频（< 0.5s，零 API 成本）。

用法：
    python3 tools/build_emergency_cache.py
    python3 tools/build_emergency_cache.py --persona bro
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.persona_manager import PersonaManager
from core.config import load_config
from voice.tts_client import TtsClient

P0_FIXED_LINES: dict[str, dict[str, str | list[str]]] = {
    "bro": {
        "gank_warning": [
            "别压了兄弟！对面有人不见了，小心来抓你！",
            "对面人没了，注意点，别被抓！",
            "有人消失了，压线收一收！",
        ],
        "gank_danger_near": [
            "兄弟快退！旁边冒人了，别贪兵！",
            "有人摸过来了，快拉开！",
            "小心身边有人，先退一步！",
        ],
        "low_hp_retreat": [
            "残血了哥们，赶紧撤出来！",
            "血不多了兄弟，别贪了快回城！",
            "再不走要交代了，赶紧退！",
        ],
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


def generate_cache(cache_dir: Path, persona_filter: str | None = None) -> int:
    cfg = load_config()
    api_key = str(cfg.tts.get("api_key") or cfg.llm.get("api_key") or "")
    tts = TtsClient(
        backend="dashscope_http",
        cache_dir=cache_dir,
        api_key=api_key,
        tts_model=str(cfg.tts.get("model") or "qwen3-tts-flash"),
    )
    pm = PersonaManager()
    count = 0

    for pid in pm.available_ids():
        if persona_filter and pid != persona_filter:
            continue
        pm.switch(pid)
        voice_name = pm.current.voice
        lines = P0_FIXED_LINES.get(pid, {})
        for event_name, spec in lines.items():
            variants = [spec] if isinstance(spec, str) else list(spec)
            for i, text in enumerate(variants):
                # 第 1 条保持原名（兼容旧缓存），其余作为轮询变体 xxx_v1.wav / xxx_v2.wav
                suffix = "" if i == 0 else f"_v{i}"
                out_path = cache_dir / f"{pid}_{event_name}{suffix}.wav"
                tts.synthesize_to_file(text, voice_name, out_path)
                print(f"[OK] {out_path.name} ({voice_name}) -> {text}")
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="批量预生成 P0 紧急预警本地语音缓存（qwen3-tts-flash）")
    parser.add_argument("--cache-dir", default=str(ROOT / "voice" / "emergency_cache"), help="缓存输出目录")
    parser.add_argument("--persona", choices=["bro", "coach", "companion"], default=None, help="仅生成指定人设")
    args = parser.parse_args()

    total = generate_cache(Path(args.cache_dir), args.persona)
    print(f"完成，共生成 {total} 条 P0 预录语音。")


if __name__ == "__main__":
    main()
