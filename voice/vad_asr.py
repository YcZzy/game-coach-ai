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
    """监听玩家说话并在开口瞬间触发打断回调。

    可传入 ``gate``（SpeechGate）在能量 VAD 之外做人声特征门控：
    - 需要连续 ``confirm_frames`` 帧人声候选才确认开口（避免单个爆音/鼓点打断播报）；
    - 确认时若候选段能量近乎恒定（持续音/BGM 垫底）则拒绝，不触发打断。
    """

    def __init__(
        self,
        on_interrupt: Callable[[], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        vad_threshold: float = 0.025,
        silence_frames_to_end: int = 8,
        gate: object | None = None,
        confirm_frames: int = 1,
    ) -> None:
        self.on_interrupt = on_interrupt
        self.on_transcript = on_transcript
        self.vad_threshold = vad_threshold
        self.silence_frames_to_end = max(1, silence_frames_to_end)
        self.gate = gate
        self.confirm_frames = max(1, int(confirm_frames))
        self.running = False
        self._in_speech = False
        self._silence_count = 0
        self._confirm_count = 0

    def feed_pcm_frame(self, pcm_s16le: bytes) -> str:
        """喂入一帧 PCM 音频，返回状态事件：idle | speech_start | speaking | speech_end。"""
        if self.gate is not None:
            active = bool(self.gate.frame_is_voiced(pcm_s16le))
        else:
            active = is_speech_active(pcm_s16le, self.vad_threshold)
        if active:
            self._silence_count = 0
            if not self._in_speech:
                self._confirm_count += 1
                if self._confirm_count < self.confirm_frames:
                    return "idle"
                if self.gate is not None and self.gate.is_stationary():
                    # 持续长音 / BGM 垫底 / 警报：不确认，也不打断正在播放的语音
                    self.gate.clear_window()
                    self._confirm_count = 0
                    return "idle"
                self._in_speech = True
                self._confirm_count = 0
                if self.on_interrupt:
                    self.on_interrupt()
                return "speech_start"
            return "speaking"

        if not self._in_speech:
            # 待确认阶段遇到音节间隙：逐帧衰减而非立即清零，避免吞掉正常说话
            if self._confirm_count > 0:
                self._confirm_count = max(0, self._confirm_count - 1)
                if self._confirm_count == 0 and self.gate is not None:
                    self.gate.clear_window()
            return "idle"

        self._silence_count += 1
        if self._silence_count >= self.silence_frames_to_end:
            self._in_speech = False
            self._silence_count = 0
            if self.gate is not None:
                self.gate.clear_window()
            return "speech_end"
        return "speaking"

    def reset(self) -> None:
        """丢弃当前正在跟踪的语音段（例如 AI 自己正在播报、麦克风被静音时）。"""
        self._in_speech = False
        self._silence_count = 0
        self._confirm_count = 0
        if self.gate is not None:
            self.gate.reset()

    def simulate_user_speech(self, text: str) -> None:
        """用于无麦克风环境下测试免提打断与提问链路。"""
        if self.on_interrupt:
            self.on_interrupt()
        if self.on_transcript:
            self.on_transcript(text)
