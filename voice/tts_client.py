"""语音合成统一接口。

优先级策略：
1. P0 紧急预警优先命中本地预录缓存（voice/emergency_cache/*.wav|.mp3），零延迟零成本；
2. 支持 console（纯打印调试）/ edge（免费 edge-tts）/ dashscope（阿里云百炼 CosyVoice）；
3. 支持打断信号 cancel_current()（立即终止正在播放的音频子进程）。
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from core.events import PersonaOutput


class TtsClient:
    """TTS 播放器与缓存管理。"""

    def __init__(
        self,
        backend: str = "console",
        cache_dir: str | Path = "voice/emergency_cache",
        play_audio: bool = False,
        api_key: str = "",
        tts_model: str = "cosyvoice-v1",
    ) -> None:
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.play_audio = play_audio
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        self.tts_model = tts_model
        self.cache_hits = 0
        self.synth_count = 0
        self._proc: subprocess.Popen[bytes] | None = None

    def find_cached_audio(self, cache_key: str | None) -> Path | None:
        if not cache_key:
            return None
        for ext in (".wav", ".mp3"):
            candidate = self.cache_dir / f"{cache_key}{ext}"
            if candidate.exists():
                return candidate
        return None

    def cancel_current(self) -> None:
        """打断当前正在播放的语音。"""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._proc = None

    def speak(self, output: PersonaOutput, voice_name: str = "zh-CN-YunxiNeural") -> str:
        """输出一条语音指令，并返回实际走过的通道标签。"""
        cached = self.find_cached_audio(output.cache_key)
        if cached is not None:
            self.cache_hits += 1
            print(f"[TTS:CACHE][{output.emotion}][P{int(output.priority)}] {output.text} ({cached.name})")
            if self.play_audio:
                self._play_file(cached)
            return "cache"

        if self.backend == "console":
            self.synth_count += 1
            tag = "LLM" if output.used_llm else "TPL"
            print(f"[TTS:{tag}][{output.emotion}][P{int(output.priority)}] {output.text}")
            return "console"

        if self.backend == "edge":
            self.synth_count += 1
            self._synthesize_and_play_edge(output, voice_name)
            return "edge"

        if self.backend == "dashscope":
            self.synth_count += 1
            self._synthesize_and_play_dashscope(output, voice_name)
            return "dashscope"

        self.synth_count += 1
        print(f"[TTS:{self.backend}][{output.emotion}][P{int(output.priority)}] {output.text}")
        return self.backend

    def _synthesize_and_play_edge(self, output: PersonaOutput, voice_name: str) -> None:
        print(f"[TTS:EDGE:{voice_name}][{output.emotion}][P{int(output.priority)}] {output.text}")
        if not self.play_audio:
            return
        try:
            import edge_tts
        except ImportError:
            print("[TTS:WARN] 未安装 edge-tts，仅打印文本。安装命令: pip install -e '.[voice]'")
            return

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        async def _save() -> None:
            await edge_tts.Communicate(output.text, voice_name).save(str(tmp_path))

        try:
            asyncio.run(_save())
            self._play_file(tmp_path)
        except Exception as exc:
            print(f"[TTS:WARN] edge-tts 合成失败: {exc}")

    def _synthesize_and_play_dashscope(self, output: PersonaOutput, voice_name: str) -> None:
        print(f"[TTS:DASHSCOPE:{voice_name}][{output.emotion}][P{int(output.priority)}] {output.text}")
        if not self.play_audio:
            return
        if not self.api_key:
            print("[TTS:WARN] 未配置 DASHSCOPE_API_KEY，仅打印文本。")
            return
        try:
            import dashscope
            from dashscope.audio.tts_v2 import SpeechSynthesizer
        except ImportError:
            print("[TTS:WARN] 未安装 dashscope，仅打印文本。安装命令: pip install -e '.[voice]'")
            return

        dashscope.api_key = self.api_key
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            synthesizer = SpeechSynthesizer(model=self.tts_model, voice=voice_name)
            audio_data = synthesizer.call(output.text)
            if audio_data:
                tmp_path.write_bytes(audio_data)
                self._play_file(tmp_path)
        except Exception as exc:
            print(f"[TTS:WARN] 阿里云百炼 CosyVoice 合成失败: {exc}")

    def _play_file(self, audio_path: Path) -> None:
        self.cancel_current()
        if sys.platform == "darwin" and shutil.which("afplay"):
            self._proc = subprocess.Popen(["afplay", str(audio_path)])
        elif shutil.which("ffplay"):
            self._proc = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(audio_path)]
            )
        else:
            print(f"[TTS:WARN] 未找到本地音频播放器（afplay/ffplay），跳过播放: {audio_path}")
