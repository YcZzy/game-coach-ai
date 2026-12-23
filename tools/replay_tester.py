"""离线录屏回放测试与量化评测基准器。

支持：
1. 无视频纯真值评估 `evaluate_predictions()`（纯标准库，可直接单测）；
2. 视频回放 + `--labels ground_truth.json` 输出量化报告：
   - 防抓预警精确率 / 召回率 / 平均提前秒数
   - 单帧处理耗时 P50 / P95
   - 可选 `--json-report` 落盘供版本对比。

标注文件示例 (ground_truth.json):
{
  "gank_windows": [{"start": 210, "end": 235, "enemy": "司马懿"}],
  "final_kda": [5, 3, 7],
  "result": "win"
}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return round(float(ordered[idx]), 2)


def evaluate_predictions(
    emitted_events: list[dict[str, Any]],
    ground_truth: dict[str, Any],
    *,
    frame_latencies_ms: list[float] | None = None,
    observed_kda: tuple[int, int, int] | None = None,
    observed_result: str | None = None,
) -> dict[str, Any]:
    """根据事件流与标注真值计算防抓精确率、召回率、平均提前秒数及 OCR 准确度。"""
    gank_preds = [
        ev for ev in emitted_events
        if str(ev.get("event")) in {"gank_warning", "gank_danger_near"}
    ]
    windows = list(ground_truth.get("gank_windows") or [])

    matched_windows: set[int] = set()
    lead_times: list[float] = []
    tp = 0
    for pred in gank_preds:
        ts = float(pred.get("ts", 0.0))
        hit_idx = -1
        for i, win in enumerate(windows):
            start = float(win.get("start", 0.0))
            end = float(win.get("end", start))
            # 提前 15 秒至窗口结束前触发都视为有效命中
            if (start - 15.0) <= ts <= end:
                hit_idx = i
                break
        if hit_idx >= 0:
            tp += 1
            if hit_idx not in matched_windows:
                matched_windows.add(hit_idx)
                lead_times.append(round(float(windows[hit_idx].get("end", ts)) - ts, 2))

    precision = round(tp / len(gank_preds), 3) if gank_preds else (1.0 if not windows else 0.0)
    recall = round(len(matched_windows) / len(windows), 3) if windows else 1.0
    avg_lead = round(sum(lead_times) / len(lead_times), 2) if lead_times else 0.0

    report: dict[str, Any] = {
        "gank_predicted": len(gank_preds),
        "gank_ground_truth": len(windows),
        "gank_true_positive": tp,
        "gank_precision": precision,
        "gank_recall": recall,
        "gank_avg_lead_sec": avg_lead,
        "latency_p50_ms": _percentile(frame_latencies_ms or [], 0.50),
        "latency_p95_ms": _percentile(frame_latencies_ms or [], 0.95),
    }
    if "final_kda" in ground_truth and observed_kda is not None:
        report["kda_exact_match"] = list(observed_kda) == list(ground_truth["final_kda"])
    if "result" in ground_truth and observed_result is not None:
        report["result_exact_match"] = str(observed_result) == str(ground_truth["result"])
    return report


def replay_video(
    video_path: str,
    persona_id: str | None = None,
    roi_profile: str = "default",
    labels_path: str | None = None,
    json_report_path: str | None = None,
) -> dict[str, Any]:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("缺少 opencv-python，请先安装：pip install -e '.[vision]'") from exc

    from adapters.m3guo.adapter import M3GuoAdapter
    from brain.llm_client import FastLlmClient
    from brain.persona_manager import PersonaManager
    from core.config import load_config
    from core.priority_queue import EventPriorityQueue
    from voice.tts_client import TtsClient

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
    emitted_records: list[dict[str, Any]] = []
    latencies: list[float] = []

    print(f"开始离线回放: {video_path} (fps={fps:.1f}, fast_step={fast_step}, persona={personas.current.id})")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % fast_step == 0:
            ts = frame_idx / fps
            t0 = time.perf_counter()
            _, events = adapter.process_frame(frame, ts)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            processed += 1
            for ev in events:
                accepted, should_interrupt = queue.push(ev, now=ts)
                if accepted and should_interrupt:
                    tts.cancel_current()
            while (pending := queue.pop()) is not None:
                out = llm.phrase_event(pending)
                tts.speak(out, voice_name=personas.current.voice)
                emitted_records.append({"ts": round(ts, 2), "event": pending.event, "priority": int(pending.priority)})
        frame_idx += 1

    cap.release()
    summary: dict[str, Any] = {
        "video": video_path,
        "frames_processed": processed,
        "emitted": len(emitted_records),
        "dropped": queue.dropped_count,
        "llm_calls": llm.call_count,
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
    }
    if labels_path:
        truth = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        summary["eval"] = evaluate_predictions(
            emitted_records,
            truth,
            frame_latencies_ms=latencies,
            observed_kda=adapter.kda,
            observed_result=adapter.last_match_result,
        )
    print(f"\n回放完成：采样 {processed} 帧，播报 {len(emitted_records)} 次，冷却丢弃 {queue.dropped_count} 次，P95={summary['latency_p95_ms']}ms。")
    if "eval" in summary:
        ev = summary["eval"]
        print(
            f"[EVAL] 防抓精确率={ev['gank_precision']:.2f} 召回率={ev['gank_recall']:.2f} "
            f"平均提前={ev['gank_avg_lead_sec']:.1f}s"
        )
    if json_report_path:
        out = Path(json_report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="梦三国录屏离线回放测试与量化评测器")
    parser.add_argument("--video", required=True, help="录屏视频路径")
    parser.add_argument("--persona", default=None, help="人设: bro | coach | companion")
    parser.add_argument("--profile", default="default", help="ROI 配置名")
    parser.add_argument("--labels", default=None, help="真值标注 JSON 路径")
    parser.add_argument("--json-report", default=None, help="导出 JSON 评测报告路径")
    args = parser.parse_args()
    replay_video(
        args.video,
        persona_id=args.persona,
        roi_profile=args.profile,
        labels_path=args.labels,
        json_report_path=args.json_report,
    )


if __name__ == "__main__":
    main()
