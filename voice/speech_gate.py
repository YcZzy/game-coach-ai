"""人声门控：把真人说话与游戏背景音乐 / 音效 / 环境噪声区分开。

背景：原始 VAD 只看音量能量，外放游戏 BGM、技能音效、系统提示音都会超过阈值，
被误判成"玩家在说话"，于是打断播报、送 ASR、触发 LLM 回答（实测日志里已出现
"咳咳咳。"、"Ha ha ha." 被当成提问）。本模块在能量 VAD 之外加一层轻量声学判定：

1. 语音频带占比：150~4000Hz 能量占全频带比例（滤掉低频鼓点、电流声）；
2. 谱平坦度：白噪声/宽频镲片高，人声浊音低；
3. 能量起伏（活跃帧 RMS 变异系数）：说话有音节强弱和停顿；长音/持续垫乐近乎恒定；
4. 谱通量（相邻活跃帧归一化频谱的 1-cos 距离）：说话时共振峰快速变化，持续音、
   警报、铃声、分解和弦变化极小。对 TTS 人声样本中位数 0.21~0.44，系统提示音/音乐 0~0.06。

numpy 不可用时自动退化为"能量阈值 + 能量起伏"两项判定。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import functools
import math
import struct

try:  # numpy 为可选依赖（随 vision 依赖一起安装）
    import numpy as _np
except Exception:  # pragma: no cover - 无 numpy 环境
    _np = None


BAND_LOW_HZ = 150.0
BAND_HIGH_HZ = 4000.0


@functools.lru_cache(maxsize=8)
def _fft_cache(sample_count: int, sample_rate: int) -> tuple[object, object]:
    """缓存汉宁窗与语音频带掩码，避免每秒 33 帧重复分配。"""
    window = _np.hanning(sample_count)
    freqs = _np.fft.rfftfreq(sample_count, d=1.0 / sample_rate)
    mask = (freqs >= BAND_LOW_HZ) & (freqs <= min(BAND_HIGH_HZ, sample_rate / 2 - 1))
    return window, mask


@dataclass
class FrameFeatures:
    rms: float
    band_ratio: float
    flatness: float
    voiced: bool
    spectrum: object | None = None  # 单位化的频带幅度谱，用于计算谱通量


class SpeechGate:
    """帧级人声候选判定 + 整段人声确认。"""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        min_rms: float = 0.02,
        min_band_ratio: float = 0.35,
        max_flatness: float = 0.45,
        stationary_cv: float = 0.10,
        min_utterance_cv: float = 0.16,
        min_flux: float = 0.10,
        min_voiced_frame_ratio: float = 0.40,
        window_frames: int = 32,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.frame_samples = max(1, int(self.sample_rate * self.frame_ms / 1000))
        self.min_rms = float(min_rms)
        self.min_band_ratio = float(min_band_ratio)
        self.max_flatness = float(max_flatness)
        self.stationary_cv = float(stationary_cv)
        self.min_utterance_cv = float(min_utterance_cv)
        self.min_flux = float(min_flux)
        self.min_voiced_frame_ratio = float(min_voiced_frame_ratio)
        self._window: deque[FrameFeatures] = deque(maxlen=max(8, int(window_frames)))

    # ---------- 帧级 ----------
    def analyze_frame(self, pcm_s16le: bytes) -> FrameFeatures:
        sample_count = len(pcm_s16le) // 2
        if sample_count <= 0:
            return FrameFeatures(0.0, 0.0, 1.0, False)
        if _np is None or sample_count < 32:
            samples = struct.unpack(f"<{sample_count}h", pcm_s16le[: sample_count * 2])
            mean = sum(samples) / sample_count
            mean_sq = sum((s - mean) * (s - mean) for s in samples) / sample_count
            rms = min(1.0, math.sqrt(mean_sq) / 32768.0)
            voiced = rms >= self.min_rms
            return FrameFeatures(rms, 1.0 if voiced else 0.0, 0.0, voiced)

        x = _np.frombuffer(pcm_s16le, dtype="<i2", count=sample_count).astype(_np.float64) / 32768.0
        x = x - x.mean()
        rms = float(_np.sqrt(_np.mean(x * x)))
        if rms < self.min_rms:
            return FrameFeatures(rms, 0.0, 1.0, False)

        window, mask = _fft_cache(sample_count, self.sample_rate)
        spectrum = _np.abs(_np.fft.rfft(x * window))
        power = spectrum * spectrum
        total_power = float(power[1:].sum()) + 1e-12
        band_power = power[mask]
        band_ratio = (float(band_power.sum()) + 1e-12) / total_power
        band_power_eps = band_power + 1e-12
        flatness = float(_np.exp(_np.mean(_np.log(band_power_eps))) / _np.mean(band_power_eps))

        band_mag = spectrum[mask]
        norm = float(_np.linalg.norm(band_mag)) + 1e-12
        unit_spectrum = band_mag / norm
        voiced = (band_ratio >= self.min_band_ratio) and (flatness <= self.max_flatness)
        return FrameFeatures(rms, band_ratio, flatness, voiced, unit_spectrum)

    def frame_is_voiced(self, pcm_s16le: bytes) -> bool:
        """判定单帧是否像人声候选，并把特征放入滑动窗口（供稳态检测用）。"""
        feat = self.analyze_frame(pcm_s16le)
        self._window.append(feat)
        return feat.voiced

    def clear_window(self) -> None:
        self._window.clear()

    def reset(self) -> None:
        self._window.clear()

    def is_stationary(self, min_active_frames: int = 6) -> bool:
        """当前候选段是否属于能量几乎恒定的持续音（长音/BGM 垫底/警报）。"""
        rms_values = [f.rms for f in self._window if f.rms >= self.min_rms]
        if len(rms_values) < min_active_frames:
            return False
        mean = sum(rms_values) / len(rms_values)
        if mean <= 1e-6:
            return True
        var = sum((v - mean) ** 2 for v in rms_values) / len(rms_values)
        return math.sqrt(var) / mean < self.stationary_cv

    # ---------- 整段 ----------
    def accept_utterance(self, pcm_s16le: bytes, sample_rate: int | None = None) -> bool:
        """整段录音是否像真人说话（用于提交 ASR 前最终把关）。"""
        sr = int(sample_rate or self.sample_rate)
        frame_samples = max(1, int(sr * self.frame_ms / 1000))
        frame_bytes = frame_samples * 2
        features: list[FrameFeatures] = []
        for offset in range(0, len(pcm_s16le) - frame_bytes + 1, frame_bytes):
            if sr == self.sample_rate:
                feat = self.analyze_frame(pcm_s16le[offset : offset + frame_bytes])
            else:
                # 仅在外部以不同采样率调用时重建特征（罕见），简单起见按帧缩放处理
                feat = self._analyze_frame_at(pcm_s16le[offset : offset + frame_bytes], sr)
            features.append(feat)
        if not features:
            return False

        active = [f for f in features if f.rms >= self.min_rms]
        if len(active) < 5:
            return False
        if len(active) / len(features) < 0.25:
            # 绝大部分是静音：敲击声、单次爆音等
            return False

        # 1) 能量起伏：持续音/稳态噪声 CV 极低
        rms_values = [f.rms for f in active]
        mean = sum(rms_values) / len(rms_values)
        var = sum((v - mean) ** 2 for v in rms_values) / len(rms_values)
        if mean > 1e-6 and math.sqrt(var) / mean < self.min_utterance_cv:
            return False

        if _np is not None:
            # 2) 频带/谱平坦度：宽带噪声、低频轰鸣占比过高则拒绝
            voiced_ratio = sum(1 for f in active if f.voiced) / len(active)
            if voiced_ratio < self.min_voiced_frame_ratio:
                return False
            # 3) 谱通量：稳态音/警报/分解和弦的相邻帧频谱几乎不变
            fluxes: list[float] = []
            prev = None
            for feat in features:
                if feat.rms < self.min_rms or feat.spectrum is None:
                    prev = None
                    continue
                if prev is not None and prev.spectrum is not None:
                    similarity = float(_np.dot(prev.spectrum, feat.spectrum))
                    fluxes.append(max(0.0, 1.0 - similarity))
                prev = feat
            if len(fluxes) >= 4:
                fluxes.sort()
                median_flux = fluxes[len(fluxes) // 2]
                if median_flux < self.min_flux:
                    return False
        return True

    def _analyze_frame_at(self, pcm_s16le: bytes, sample_rate: int) -> FrameFeatures:
        """按指定采样率分析一帧（外部音频与门控采样率不一致时使用）。"""
        if _np is None:
            return self.analyze_frame(pcm_s16le)
        sample_count = len(pcm_s16le) // 2
        if sample_count < 32:
            return self.analyze_frame(pcm_s16le)
        x = _np.frombuffer(pcm_s16le, dtype="<i2", count=sample_count).astype(_np.float64) / 32768.0
        x = x - x.mean()
        rms = float(_np.sqrt(_np.mean(x * x)))
        if rms < self.min_rms:
            return FrameFeatures(rms, 0.0, 1.0, False)
        window, mask = _fft_cache(sample_count, sample_rate)
        spectrum = _np.abs(_np.fft.rfft(x * window))
        power = spectrum * spectrum
        total_power = float(power[1:].sum()) + 1e-12
        band_power = power[mask]
        band_ratio = (float(band_power.sum()) + 1e-12) / total_power
        band_power_eps = band_power + 1e-12
        flatness = float(_np.exp(_np.mean(_np.log(band_power_eps))) / _np.mean(band_power_eps))
        band_mag = spectrum[mask]
        norm = float(_np.linalg.norm(band_mag)) + 1e-12
        voiced = (band_ratio >= self.min_band_ratio) and (flatness <= self.max_flatness)
        return FrameFeatures(rms, band_ratio, flatness, voiced, band_mag / norm)
