"""Windows 麦克风免提采集与打断监听循环（生产级异步设计）。

特性：
1. 音频回调线程只做内存搬运与 VAD / 门控判定，绝不阻塞在云端 ASR HTTP 请求上；
2. 内置 pre-roll 环形缓冲（默认保留开口前 ~210ms 音频），防止吞掉句首第一个字；
3. 内置最小有效时长过滤（默认 < 250ms 的键盘声/咳嗽声直接丢弃，省钱防误触）；
4. 两种触发方式（config.yaml 的 asr.trigger_mode）：
   - vad：免提自动识别。能量 VAD 之外再过一层 SpeechGate 人声门控（频带占比 /
     谱平坦度 / 能量起伏 / 谱通量），持续 BGM 垫乐、警报音、提示音不会触发打断和问答；
   - ptt：按住说话（默认 F8，可配置）。只有按住按键时才录音，外放游戏音乐/角色台词
     完全不会误触发，嘈杂环境推荐；
5. 仅在 Windows 真机采音时懒加载可选依赖 `sounddevice`（pip install sounddevice）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import queue
import sys
import threading
import time
from typing import Any

from voice.asr_client import DashScopeAsrClient, pcm_to_wav_bytes
from voice.speech_gate import SpeechGate
from voice.vad_asr import VoiceInputController, compute_pcm_rms

_VK_NAMES: dict[str, int] = {
    **{f"F{i}": 0x6F + i for i in range(1, 13)},
    "RCONTROL": 0xA3,
    "RCTRL": 0xA3,
    "LCONTROL": 0xA2,
    "RSHIFT": 0xA1,
    "LSHIFT": 0xA0,
    "RALT": 0xA5,
    "LALT": 0xA4,
    "CAPSLOCK": 0x14,
    "SPACE": 0x20,
    "MOUSE4": 0x05,
    "MOUSE5": 0x06,
    "MIDDLEMOUSE": 0x04,
}
_VK_ALIASES = {
    "RIGHTCTRL": "RCONTROL",
    "RIGHTCTRLKEY": "RCONTROL",
    "LEFTCTRL": "LCONTROL",
    "RIGHTSHIFT": "RSHIFT",
    "LEFTSHIFT": "LSHIFT",
    "RIGHTALT": "RALT",
    "LEFTALT": "LALT",
    "X1": "MOUSE4",
    "X2": "MOUSE5",
}


def resolve_vk(name: str | None) -> int | None:
    """把配置里的按键名解析为 Windows 虚拟键码；无法识别返回 None。"""
    key = str(name or "").strip().upper().replace(" ", "").replace("-", "").replace("_", "")
    key = _VK_ALIASES.get(key, key)
    return _VK_NAMES.get(key)


def make_key_check(key_name: str) -> Callable[[], bool]:
    """生成一个轮询指定按键是否按下的函数（Windows GetAsyncKeyState）。"""
    vk = resolve_vk(key_name)
    if vk is None:
        raise ValueError(f"不支持的按键名: {key_name}")
    if sys.platform != "win32":
        return lambda: False

    def _is_down() -> bool:
        try:
            import ctypes

            return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
        except Exception:
            return False

    return _is_down


class WindowsMicListener:
    """采集 16kHz 16-bit 单声道麦克风音频，驱动 VAD / 门控并异步送云端 ASR。"""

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
        mute_check: Callable[[], bool] | None = None,
        trigger_mode: str = "vad",
        ptt_check: Callable[[], bool] | None = None,
        gate: SpeechGate | None = None,
        confirm_frames: int = 6,
        max_speech_sec: float = 12.0,
        min_ptt_rms: float = 0.006,
    ) -> None:
        self.asr_client = asr_client
        self.on_transcript = on_transcript
        # 返回 True 时丢弃当前麦克风帧（AI 自己正在播放语音时静音，避免回声触发打断/自问自答）
        self.mute_check = mute_check
        self.trigger_mode = "ptt" if str(trigger_mode).lower() == "ptt" else "vad"
        self.ptt_check = ptt_check
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.min_speech_bytes = int(sample_rate * 2 * (min_speech_ms / 1000.0))
        self.max_speech_bytes = int(sample_rate * 2 * max(1.0, float(max_speech_sec)))
        self.min_ptt_rms = float(min_ptt_rms)

        # 免提模式默认启用人声门控；按住说话模式不需要门控（按键本身就是意图）
        if self.trigger_mode == "vad":
            self.gate: SpeechGate | None = gate or SpeechGate(
                sample_rate=sample_rate,
                frame_ms=frame_ms,
                min_rms=min(0.02, float(vad_threshold)),
            )
            effective_confirm = max(1, int(confirm_frames))
        else:
            self.gate = None
            effective_confirm = 1

        self.vad = VoiceInputController(
            on_interrupt=on_interrupt,
            on_transcript=on_transcript,
            vad_threshold=vad_threshold,
            silence_frames_to_end=silence_frames_to_end,
            gate=self.gate,
            confirm_frames=effective_confirm,
        )
        self._pre_roll: deque[bytes] = deque(maxlen=max(0, pre_roll_frames))
        self._buffer = bytearray()
        self._ptt_active = False
        self._utterance_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=8)
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()

        # 统计指标，方便排查误触与丢帧
        self.dropped_short_count = 0
        self.rejected_bg_count = 0
        self.dropped_quiet_count = 0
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

        if self.trigger_mode == "ptt":
            # 按住按键但全程几乎没声音（误触/静音麦）：不送 ASR
            rms = compute_pcm_rms(pcm)
            if rms < self.min_ptt_rms:
                self.dropped_quiet_count += 1
                print(f"[MIC] 录音里几乎没有声音（rms={rms:.4f}，请检查麦克风或说话音量），已忽略。", flush=True)
                return None
        elif self.gate is not None:
            # 免提模式整段复核：把持续 BGM、警报、提示音、键盘连击挡在 ASR 之外
            if not self.gate.accept_utterance(pcm, sample_rate=self.sample_rate):
                self.rejected_bg_count += 1
                print("[MIC] 已过滤非人声片段（疑似背景音乐/环境噪声），不送识别。", flush=True)
                return None

        wav_bytes = pcm_to_wav_bytes(pcm, sample_rate=self.sample_rate, channels=1)
        self.submitted_count += 1
        if self.trigger_mode == "ptt":
            print(f"[MIC] 录音结束，正在识别（{len(pcm) / 2 / self.sample_rate:.1f}s）...", flush=True)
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

    def _process_ptt_frame(self, pcm_s16le: bytes, sync: bool) -> str | None:
        """按住说话模式：仅按键按下期间录音，松开即收尾提交。"""
        pressed = bool(self.ptt_check and self.ptt_check())
        if pressed:
            if not self._ptt_active:
                self._ptt_active = True
                self._buffer.clear()
                self.vad.reset()
                print(f"[MIC] 检测到按键，开始录音（松开结束）...", flush=True)
                # 玩家主动按键说话：立即打断当前播报
                if self.vad.on_interrupt:
                    self.vad.on_interrupt()
                for old in self._pre_roll:
                    self._buffer.extend(old)
                self._pre_roll.clear()
            self._buffer.extend(pcm_s16le)
            if len(self._buffer) >= self.max_speech_bytes:
                # 单次按住过长：强制收尾，避免缓冲无限增长
                self._ptt_active = False
                self.vad.reset()
                self._pre_roll.clear()
                return self._finalize_utterance(sync=sync)
            return None

        if self._ptt_active:
            self._ptt_active = False
            self.vad.reset()
            self._pre_roll.clear()
            duration = len(self._buffer) / 2 / self.sample_rate
            print(f"[MIC] 松开按键：本次录音 {duration:.2f}s", flush=True)
            return self._finalize_utterance(sync=sync)

        # 未按键：只在内存里滚动保存 pre-roll 供按键瞬间补上句首；AI 播报期间不留
        if self.mute_check is not None and self.mute_check():
            self._pre_roll.clear()
            return None
        self._pre_roll.append(pcm_s16le)
        return None

    def process_frame(self, pcm_s16le: bytes, sync: bool = True) -> str | None:
        """处理一帧 PCM 音频。

        - sync=True（默认）：同步转写，方便单元测试直接拿到返回值；
        - sync=False（实机回调）：投递后台异步队列，不阻塞麦克风回调。
        """
        if self.trigger_mode == "ptt":
            return self._process_ptt_frame(pcm_s16le, sync=sync)

        if self.mute_check is not None and self.mute_check():
            # AI 正在播报：丢弃输入并重置 VAD / 门控状态，防止把自己的声音录进去
            self._buffer.clear()
            self._pre_roll.clear()
            self.vad.reset()
            return None

        state = self.vad.feed_pcm_frame(pcm_s16le)
        if state == "idle":
            self._pre_roll.append(pcm_s16le)
            return None
        if state == "speech_start":
            for old in self._pre_roll:
                self._buffer.extend(old)
            self._pre_roll.clear()
            self._buffer.extend(pcm_s16le)
            if len(self._buffer) >= self.max_speech_bytes:
                self.vad.reset()
                return self._finalize_utterance(sync=sync)
            return None
        if state == "speaking":
            self._buffer.extend(pcm_s16le)
            if len(self._buffer) >= self.max_speech_bytes:
                # 持续背景音导致迟迟不结束：强制截断收尾（大概率会在整段复核时被过滤）
                self.vad.reset()
                self._pre_roll.clear()
                return self._finalize_utterance(sync=sync)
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

        if self.trigger_mode == "ptt":
            print(f"[MIC] 已启动 Windows 麦克风监听（{self.sample_rate}Hz，按住说话模式）...")
        else:
            print(f"[MIC] 已启动 Windows 麦克风免提监听（{self.sample_rate}Hz，已启用人声门控，按 Ctrl+C 停止）...")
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
