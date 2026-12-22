"""离线录屏回放测试器。

不用每次改规则都开一把 30 分钟梦三：
用一段录屏视频即可快速验证双速采样、OCR 解析、冷却去重和人设播报。

用法：
    python3 tools/replay_tester.py --video path/to/match.mp4 --persona coach
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.m3guo.adapter import M3GuoAdapter
from brain.llm_client import FastLlmClient
from brain.persona_manager import PersonaManager
from core.config import load_config
from core.priority_queue import EventPriorityQueue
from voice.tts_client import TtsClient


def replay_video(video_path: str, persona_id: str | None = None, roi_profile: str = "default") -> None:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("缺少 opencv-python，请先安装：pip install -e '.[vision]'") from exc

    cfg = load_config()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fast_step = max(1, int(round(fps / max(0.5, float(cfg.vision.get("fast_fps", 2.5))))))

    adapter = M3GuoAdapter(
        roi_profile=roi_profile,
        slow_interval_sec=float(cfg.vision.get("slow_interval_sec", 2.5)),
        rules_config=cfg.rules,
    )
    queue = EventPriorityQueue()
    personas = PersonaManager(default_persona=persona_id or cfg.persona)
    llm = FastLlmClient(cfg.llm, personas)
    tts = TtsClient(backend=cfg.tts.get("backend", "console"), cache_dir=cfg.tts.get("cache_dir", "voice/emergency_cache"))

    frame_idx = 0
    processed = 0
    emitted = 0

    print(f"开始离线回放: {video_path} (fps={fps:.1f}, fast_step={fast_step}, persona={personas.current.id})")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % fast_step == 0:
            ts = frame_idx / fps
            _, events = adapter.process_frame(frame, ts)
            processed += 1
            for ev in events:
                accepted, should_interrupt = queue.push(ev, now=ts)
                if accepted and should_interrupt:
                    tts.cancel_current()
            while (pending := queue.pop()) is not None:
                out = llm.phrase_event(pending)
                tts.speak(out, voice_name=personas.current.voice)
                emitted += 1
        frame_idx += 1

    cap.release()
    print(f"\n回放完成：采样 {processed} 帧，播报 {emitted} 次，冷却丢弃 {queue.dropped_count} 次，LLM 调用 {llm.call_count} 次。")


def main() -> None:
    parser = argparse.ArgumentParser(description="梦三国录屏离线回放测试器")
    parser.add_argument("--video", required=True, help="录屏视频路径")
    parser.add_argument("--persona", default=None, help="人设: bro | coach | companion")
    parser.add_argument("--profile", default="default", help="ROI 配置名")
    args = parser.parse_args()
    replay_video(args.video, persona_id=args.persona, roi_profile=args.profile)


if __name__ == "__main__":
    main()
