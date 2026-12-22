"""免提语音活动检测（VAD）与 ASR 接口封装。

设计要点：
1. 提供纯标准库的 PCM 音量能量（RMS）计算与简易 VAD 判断，零依赖即可单测；
2. 开口瞬间触发 on_interrupt 回调，立即打断正在播放的 AI 语音；
3. 云端转写预留百炼兼容 HTTP 接口，未接入麦克风设备时也可通过 simulate_user_speech() 调试。
"""

from __future__ import annotations

from collections.abc import Callable
import math
import struct


def compute_pcm_rms(pcm_s16le: bytes) -> float:
    """计算 16-bit 小端单声道 PCM 音频的均方根能量（归一化到 0.0 ~ 1.0）。"""
    sample_count = len(pcm_s16le) // 2
    if sample_count == 0:
        return 0.0
    samples = struct.unpack(f"<{sample_count}h", pcm_s16le[: sample_count * 2])
    mean_sq = sum(s * s for s in samples) / sample_count
    return min(1.0, math.sqrt(mean_sq) / 32768.0)


def is_speech_active(pcm_s16le: bytes, threshold: float = 0.025) -> bool:
    """简易 VAD：判断当前音频帧是否达到清晰人声能量阈值。"""
    return compute_pcm_rms(pcm_s16le) >= threshold


class VoiceInputController:
    """监听玩家说话并在开口瞬间触发打断回调。"""

    def __init__(
        self,
        on_interrupt: Callable[[], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        vad_threshold: float = 0.025,
        silence_frames_to_end: int = 8,
    ) -> None:
        self.on_interrupt = on_interrupt
        self.on_transcript = on_transcript
        self.vad_threshold = vad_threshold
        self.silence_frames_to_end = max(1, silence_frames_to_end)
        self.running = False
        self._in_speech = False
        self._silence_count = 0

    def feed_pcm_frame(self, pcm_s16le: bytes) -> str:
        """喂入一帧 PCM 音频，返回状态事件：idle | speech_start | speaking | speech_end。"""
        active = is_speech_active(pcm_s16le, self.vad_threshold)
        if active:
            self._silence_count = 0
            if not self._in_speech:
                self._in_speech = True
                if self.on_interrupt:
                    self.on_interrupt()
                return "speech_start"
            return "speaking"

        if self._in_speech:
            self._silence_count += 1
            if self._silence_count >= self.silence_frames_to_end:
                self._in_speech = False
                self._silence_count = 0
                return "speech_end"
            return "speaking"
        return "idle"

    def simulate_user_speech(self, text: str) -> None:
        """用于无麦克风环境下测试免提打断与提问链路。"""
        if self.on_interrupt:
            self.on_interrupt()
        if self.on_transcript:
            self.on_transcript(text)
