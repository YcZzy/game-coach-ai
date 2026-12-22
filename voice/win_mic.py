"""Windows 麦克风免提采集与打断监听循环。

依赖说明：
- 核心 VAD/打断/PCM→WAV 全部为纯标准库；
- 仅在 Windows 上实际开启麦克风时懒加载可选依赖 `sounddevice`（pip install sounddevice）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from voice.asr_client import DashScopeAsrClient, pcm_to_wav_bytes
from voice.vad_asr import VoiceInputController


class WindowsMicListener:
    """采集 16kHz 16-bit 单声道麦克风音频，驱动 VAD 打断并自动送云端 ASR。"""

    def __init__(
        self,
        asr_client: DashScopeAsrClient,
        on_interrupt: Callable[[], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        vad_threshold: float = 0.025,
        silence_frames_to_end: int = 18,
    ) -> None:
        self.asr_client = asr_client
        self.on_transcript = on_transcript
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.vad = VoiceInputController(
            on_interrupt=on_interrupt,
            on_transcript=on_transcript,
            vad_threshold=vad_threshold,
            silence_frames_to_end=silence_frames_to_end,
        )
        self._buffer = bytearray()

    def process_frame(self, pcm_s16le: bytes) -> str | None:
        """处理一帧 PCM 音频；说完一句话时自动调用 ASR 并返回文本。"""
        state = self.vad.feed_pcm_frame(pcm_s16le)
        if state in {"speech_start", "speaking"}:
            self._buffer.extend(pcm_s16le)
            return None
        if state == "speech_end" and self._buffer:
            wav_bytes = pcm_to_wav_bytes(bytes(self._buffer), sample_rate=self.sample_rate, channels=1)
            self._buffer.clear()
            text = self.asr_client.transcribe_wav(wav_bytes)
            if text and self.on_transcript:
                self.on_transcript(text)
            return text or None
        return None

    def run_forever(self) -> None:
        """在 Windows 本机开启麦克风阻塞监听（Ctrl+C 退出）。"""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Windows 麦克风采音需要安装可选依赖：pip install sounddevice") from exc

        def _callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:  # noqa: ARG001
            self.process_frame(bytes(indata))

        print(f"[MIC] 已启动 Windows 麦克风免提监听（{self.sample_rate}Hz, 按 Ctrl+C 停止）...")
        with sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_samples,
            dtype="int16",
            channels=1,
            callback=_callback,
        ):
            try:
                import time

                while True:
                    time.sleep(0.2)
            except KeyboardInterrupt:
                print("\n[MIC] 已停止麦克风监听。")
