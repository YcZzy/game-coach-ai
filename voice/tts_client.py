"""语音合成统一接口（纯标准库 HTTP 直连阿里云百炼 qwen3-tts-flash）。

设计要点：
1. 零重型 SDK 依赖，直接使用 Python 标准库 urllib 调用 HTTPS REST API；
2. P0 紧急预警优先命中本地预录缓存（voice/emergency_cache/*.wav|.mp3），零延迟零成本；
3. 支持 console（纯文字调试）/ dashscope_http（百炼 qwen3-tts-flash 直连）；
4. 支持打断信号 cancel_current()（立即终止正在播放的音频子进程）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

from core.events import PersonaOutput

DASHSCOPE_TTS_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"


class TtsClient:
    """TTS 播放器与缓存管理。"""

    def __init__(
        self,
        backend: str = "console",
        cache_dir: str | Path = "voice/emergency_cache",
        play_audio: bool = False,
        api_key: str = "",
        tts_model: str = "qwen3-tts-flash",
        endpoint: str = DASHSCOPE_TTS_URL,
        timeout_sec: float = 15.0,
    ) -> None:
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.play_audio = play_audio
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        self.tts_model = tts_model
        self.endpoint = endpoint
        self.timeout_sec = timeout_sec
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
        if sys.platform == "win32":
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._proc = None

    def synthesize_to_file(self, text: str, voice_name: str, out_path: Path) -> Path:
        """调用阿里云百炼 qwen3-tts-flash HTTP API 并将音频下载到 out_path。"""
        if not self.api_key:
            raise RuntimeError("未配置 DASHSCOPE_API_KEY")

        payload = json.dumps(
            {
                "model": self.tts_model,
                "input": {"text": text, "voice": voice_name},
                "parameters": {"language_type": "Chinese"},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        audio_url = str((data.get("output") or {}).get("audio", {}).get("url") or "")
        if not audio_url:
            raise RuntimeError(f"百炼 TTS 未返回音频 URL: {data}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(audio_url, timeout=self.timeout_sec) as audio_resp:
            out_path.write_bytes(audio_resp.read())
        return out_path

    def speak(self, output: PersonaOutput, voice_name: str = "Dylan") -> str:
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

        if self.backend in {"dashscope", "dashscope_http"}:
            self.synth_count += 1
            self._speak_dashscope_http(output, voice_name)
            return "dashscope_http"

        self.synth_count += 1
        print(f"[TTS:{self.backend}][{output.emotion}][P{int(output.priority)}] {output.text}")
        return self.backend

    def _speak_dashscope_http(self, output: PersonaOutput, voice_name: str) -> None:
        print(f"[TTS:QWEN3:{voice_name}][{output.emotion}][P{int(output.priority)}] {output.text}")
        if not self.play_audio:
            return
        if not self.api_key:
            print("[TTS:WARN] 未配置 DASHSCOPE_API_KEY，仅打印文本。")
            return

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            self.synthesize_to_file(output.text, voice_name, tmp_path)
            self._play_file(tmp_path)
        except Exception as exc:
            print(f"[TTS:WARN] qwen3-tts-flash 调用失败: {exc}")

    def _play_file(self, audio_path: Path) -> None:
        self.cancel_current()
        # Windows 优先使用标准库 winsound（零外部依赖、支持毫秒级打断 .wav）
        if sys.platform == "win32" and audio_path.suffix.lower() == ".wav":
            try:
                import winsound

                winsound.PlaySound(str(audio_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
                return
            except Exception as exc:
                print(f"[TTS:WARN] winsound 播放失败，尝试回退播放器: {exc}")
        if sys.platform == "darwin" and shutil.which("afplay"):
            self._proc = subprocess.Popen(["afplay", str(audio_path)])
        elif shutil.which("ffplay"):
            self._proc = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(audio_path)]
            )
        else:
            print(f"[TTS:WARN] 未找到本地音频播放器（winsound/ffplay），跳过播放: {audio_path}")
