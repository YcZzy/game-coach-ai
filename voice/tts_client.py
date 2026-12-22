"""语音合成统一接口。

优先级策略：
1. P0 紧急预警优先命中本地预录缓存（voice/emergency_cache/*.wav），零延迟零成本；
2. 支持 console（纯打印调试）/ edge（edge-tts 免费验证）/ cloud（预留拟人 TTS）；
3. 支持打断信号 cancel_current()。
"""

from __future__ import annotations

from pathlib import Path

from core.events import PersonaOutput


class TtsClient:
    """TTS 播放器与缓存管理。"""

    def __init__(self, backend: str = "console", cache_dir: str | Path = "voice/emergency_cache", play_audio: bool = False) -> None:
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.play_audio = play_audio
        self.cache_hits = 0
        self.synth_count = 0

    def find_cached_audio(self, cache_key: str | None) -> Path | None:
        if not cache_key:
            return None
        for ext in (".wav", ".mp3"):
            candidate = self.cache_dir / f"{cache_key}{ext}"
            if candidate.exists():
                return candidate
        return None

    def cancel_current(self) -> None:
        """打断当前正在播放的语音（Phase 2 接入实际播放器进程/通道停止）。"""

    def speak(self, output: PersonaOutput, voice_name: str = "zh-CN-YunxiNeural") -> str:
        """输出一条语音指令，并返回实际走过的通道标签。"""
        cached = self.find_cached_audio(output.cache_key)
        if cached is not None:
            self.cache_hits += 1
            print(f"[TTS:CACHE][{output.emotion}][P{int(output.priority)}] {output.text} ({cached.name})")
            return "cache"

        if self.backend == "console":
            self.synth_count += 1
            tag = "LLM" if output.used_llm else "TPL"
            print(f"[TTS:{tag}][{output.emotion}][P{int(output.priority)}] {output.text}")
            return "console"

        if self.backend == "edge":
            self.synth_count += 1
            self._synthesize_edge_stub(output, voice_name)
            return "edge"

        self.synth_count += 1
        print(f"[TTS:{self.backend}][{output.emotion}][P{int(output.priority)}] {output.text}")
        return self.backend

    @staticmethod
    def _synthesize_edge_stub(output: PersonaOutput, voice_name: str) -> None:
        print(f"[TTS:EDGE:{voice_name}][{output.emotion}][P{int(output.priority)}] {output.text}")
