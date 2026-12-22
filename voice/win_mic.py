"""Windows 麦克风免提采集与打断监听循环（生产级异步设计）。

特性：
1. 音频回调线程只做内存搬运与 VAD 判定，绝不阻塞在云端 ASR HTTP 请求上；
2. 内置 pre-roll 环形缓冲（默认保留开口前 ~210ms 音频），防止吞掉句首第一个字；
3. 内置最小有效时长过滤（默认 < 250ms 的键盘声/咳嗽声直接丢弃，省钱防误触）；
4. 仅在 Windows 真机采音时懒加载可选依赖 `sounddevice`（pip install sounddevice）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import queue
import threading
import time
from typing import Any

from voice.asr_client import DashScopeAsrClient, pcm_to_wav_bytes
from voice.vad_asr import VoiceInputController


class WindowsMicListener:
    """采集 16kHz 16-bit 单声道麦克风音频，驱动 VAD 打断并异步送云端 ASR。"""

    def __init__(
        self,
        asr_client: DashScopeAsrClient,
        on_interrupt: Callable[[], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        vad_threshold: float = 0.025,
        silence_frames_to_end: int = 18,
        pre_roll_frames: int = 7,
        min_speech_ms: int = 250,
    ) -> None:
        self.asr_client = asr_client
        self.on_transcript = on_transcript
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.min_speech_bytes = int(sample_rate * 2 * (min_speech_ms / 1000.0))

        self.vad = VoiceInputController(
            on_interrupt=on_interrupt,
            on_transcript=on_transcript,
            vad_threshold=vad_threshold,
            silence_frames_to_end=silence_frames_to_end,
        )
        self._pre_roll: deque[bytes] = deque(maxlen=max(0, pre_roll_frames))
        self._buffer = bytearray()
        self._utterance_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=8)
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()

        # 统计指标，方便排查误触与丢帧
        self.dropped_short_count = 0
        self.submitted_count = 0

    def start_worker(self) -> None:
        """启动后台异步 ASR 转写线程。"""
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._worker_loop, name="m3guo-asr-worker", daemon=True)
        self._worker.start()

    def stop_worker(self) -> None:
        self._stop_event.set()
        try:
            self._utterance_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                wav_bytes = self._utterance_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if wav_bytes is None:
                break
            text = self.asr_client.transcribe_wav(wav_bytes)
            if text and self.on_transcript:
                self.on_transcript(text)

    def _finalize_utterance(self, sync: bool = False) -> str | None:
        pcm = bytes(self._buffer)
        self._buffer.clear()
        if len(pcm) < self.min_speech_bytes:
            self.dropped_short_count += 1
            return None

        wav_bytes = pcm_to_wav_bytes(pcm, sample_rate=self.sample_rate, channels=1)
        self.submitted_count += 1
        if sync:
            text = self.asr_client.transcribe_wav(wav_bytes)
            if text and self.on_transcript:
                self.on_transcript(text)
            return text or None

        try:
            self._utterance_queue.put_nowait(wav_bytes)
        except queue.Full:
            # 队满时丢弃最旧一条，保证实时性
            try:
                self._utterance_queue.get_nowait()
            except queue.Empty:
                pass
            self._utterance_queue.put_nowait(wav_bytes)
        return None

    def process_frame(self, pcm_s16le: bytes, sync: bool = True) -> str | None:
        """处理一帧 PCM 音频。

        - sync=True（默认）：同步转写，方便单元测试直接拿到返回值；
        - sync=False（实机回调）：投递后台异步队列，不阻塞麦克风回调。
        """
        state = self.vad.feed_pcm_frame(pcm_s16le)
        if state == "idle":
            self._pre_roll.append(pcm_s16le)
            return None
        if state == "speech_start":
            for old in self._pre_roll:
                self._buffer.extend(old)
            self._pre_roll.clear()
            self._buffer.extend(pcm_s16le)
            return None
        if state == "speaking":
            self._buffer.extend(pcm_s16le)
            return None
        if state == "speech_end" and self._buffer:
            return self._finalize_utterance(sync=sync)
        return None

    def run_forever(self) -> None:
        """在 Windows 本机开启麦克风阻塞监听（Ctrl+C 退出）。"""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Windows 麦克风采音需要安装可选依赖：pip install sounddevice") from exc

        self.start_worker()

        def _callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:  # noqa: ARG001
            self.process_frame(bytes(indata), sync=False)

        print(f"[MIC] 已启动 Windows 麦克风免提监听（{self.sample_rate}Hz, 按 Ctrl+C 停止）...")
        try:
            with sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=self.frame_samples,
                dtype="int16",
                channels=1,
                callback=_callback,
            ):
                while not self._stop_event.is_set():
                    time.sleep(0.2)
        except KeyboardInterrupt:
            print("\n[MIC] 已停止麦克风监听。")
        finally:
            self.stop_worker()
