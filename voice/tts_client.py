"""语音合成统一接口（纯标准库 HTTP 直连阿里云百炼 qwen3-tts-flash）。

设计要点：
1. 零重型 SDK 依赖，直接使用 Python 标准库 urllib 调用 HTTPS REST API；
2. P0 紧急预警优先命中本地预录缓存（voice/emergency_cache/*.wav|.mp3），零延迟零成本；
3. 支持 console（纯文字调试）/ dashscope_http（百炼 qwen3-tts-flash 直连）；
4. 支持打断信号 cancel_current()（立即终止正在播放的音频子进程）。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any
import urllib.error
import urllib.request
import wave

from core.events import PersonaOutput
from voice.text_sanitizer import sanitize_for_tts

DASHSCOPE_TTS_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
RUNTIME_CACHE_KEEP = 60
ALERT_CHIME_FILENAME = "_alert_chime.wav"


def ensure_alert_chime(path: Path) -> Path:
    """用纯标准库生成短促清脆的 0.14s 战术预警提示音 WAV（零依赖，仅生成一次）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 100:
        return path
    sample_rate = 24000
    beeps = ((880.0, 0.055), (0.0, 0.025), (1174.66, 0.06))
    frames = bytearray()
    for freq, dur in beeps:
        n_samples = max(1, int(sample_rate * dur))
        fade = max(1, int(sample_rate * 0.008))
        for i in range(n_samples):
            if freq <= 0.0:
                val = 0
            else:
                env = 1.0
                if i < fade:
                    env = i / float(fade)
                elif i >= n_samples - fade:
                    env = (n_samples - 1 - i) / float(fade)
                sample = math.sin(2.0 * math.pi * freq * (i / float(sample_rate))) * 0.28 * env
                val = int(max(-32767, min(32767, sample * 32767)))
            frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return path


def normalize_wav_bytes(data: bytes) -> bytes:
    """修正 WAV 头的 RIFF/data 块长度为实际字节数。

    百炼 qwen3-tts-flash 返回的 WAV 使用流式占位长度（如 0x7FFFFFxx，按采样率折算约 12 小时），
    Windows winsound 会因此解析失败/静音。这里按实际文件内容重写各 chunk 长度。
    """
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return data
    chunks: list[tuple[bytes, bytes]] = []
    pos = 12
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        declared = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        start = pos + 8
        remaining = len(data) - start
        if declared > remaining:
            # 声明长度超过文件实际剩余字节（占位大数或截断）：按剩余内容截取到文件尾
            payload = data[start:]
            pos = len(data)
        else:
            payload = data[start : start + declared]
            pos = start + declared + (declared & 1)
        chunks.append((cid, payload))
    if not chunks:
        return data
    parts = [b"WAVE"]
    for cid, payload in chunks:
        parts.append(cid)
        parts.append(struct.pack("<I", len(payload)))
        parts.append(payload)
        if len(payload) & 1:
            parts.append(b"\x00")
    body = b"".join(parts)
    out = b"RIFF" + struct.pack("<I", len(body)) + body
    return out if out != data else data


def ensure_wav_file_valid(path: Path) -> bool:
    """就地修正已有 WAV 缓存文件的头部长度；已合法时只读前 12 字节避免整文件读入内存。"""
    try:
        file_size = path.stat().st_size
        if file_size >= 44:
            with path.open("rb") as f:
                head = f.read(44)
            if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
                declared_riff = struct.unpack("<I", head[4:8])[0]
                if declared_riff == file_size - 8:
                    # 常见标准头且 RIFF 长度一致：再确认 data 块未溢出
                    if head[36:40] == b"data":
                        declared_data = struct.unpack("<I", head[40:44])[0]
                        if declared_data == file_size - 44:
                            return False
        data = path.read_bytes()
        fixed = normalize_wav_bytes(data)
        if fixed != data:
            path.write_bytes(fixed)
            return True
    except OSError:
        pass
    return False


def detect_audio_ext(data: bytes, content_type: str = "", url: str = "") -> str:
    """按音频魔数、Content-Type、URL 后缀推断真实音频格式，避免统一写死 .wav 导致播放失败。"""
    head = data[:16]
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return ".wav"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return ".mp3"
    if head[:4] == b"OggS":
        return ".ogg"
    if head[:4] == b"fLaC":
        return ".flac"
    ct = content_type.lower()
    if "mpeg" in ct or "mp3" in ct:
        return ".mp3"
    if "wav" in ct:
        return ".wav"
    if "ogg" in ct:
        return ".ogg"
    path = url.lower().split("?", 1)[0]
    for ext in (".wav", ".mp3", ".ogg", ".flac"):
        if path.endswith(ext):
            return ext
    return ".wav"


def concat_wav_segments(paths: list[Path], out_path: Path | None = None) -> bytes | None:
    """用纯标准库 wave 将多段同采样率/声道/位宽 WAV 无缝拼接（用于 P0 本地双段秒播）。"""
    valid = [p for p in paths if p and p.exists() and p.stat().st_size > 44]
    if not valid:
        return None
    params = None
    chunks: list[bytes] = []
    for path in valid:
        try:
            ensure_wav_file_valid(path)
            with wave.open(str(path), "rb") as wf:
                cur_params = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
                if params is None:
                    params = cur_params
                elif cur_params != params:
                    return None
                chunks.append(wf.readframes(wf.getnframes()))
        except Exception:
            return None
    if params is None or not chunks:
        return None
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(params[0])
        out.setsampwidth(params[1])
        out.setframerate(params[2])
        for data in chunks:
            out.writeframes(data)
    raw = buf.getvalue()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
    return raw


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
        p0_mode: str = "cache_first",
    ) -> None:
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.play_audio = play_audio
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        self.tts_model = tts_model
        self.endpoint = endpoint
        self.timeout_sec = timeout_sec
        # cache_first=优先预录通用 P0 | segmented_local=本地双段拼接(<150ms) | hybrid=提示音+动态播报
        mode_norm = str(p0_mode).strip().lower()
        if mode_norm not in {"cache_first", "segmented_local", "hybrid"}:
            mode_norm = "cache_first"
        self.p0_mode = mode_norm
        self.cache_hits = 0
        self.synth_count = 0
        self._proc: subprocess.Popen[bytes] | None = None
        # 游戏事件播报（主线程）与语音问答回复（ASR 工作线程）可能同时触发，串行化播放/打断操作
        self._play_lock = threading.RLock()
        # 单调递增播放代次：cancel_current() 递增后，仍在后台下载音频的旧请求会被丢弃
        self._play_gen = 0
        # 正在播放（含尾音）截止时刻（monotonic）；播放期间麦克风静音，避免自己的声音被识别成玩家提问
        self._speaking_until = 0.0
        self._recent_texts: deque[tuple[float, str]] = deque(maxlen=8)
        # P0 预录变体轮询计数与路径缓存（避免每次 P0 都做磁盘 glob）
        self._cache_turn: dict[str, int] = {}
        self._cache_files: dict[str, list[Path]] = {}
        self._cache_validated: set[Path] = set()

    def is_speaking(self) -> bool:
        """是否正在播放（或刚播完的尾音窗口内）。"""
        return bool(self.play_audio) and time.monotonic() < self._speaking_until

    def wait_until_idle(self, timeout_sec: float = 3.0) -> bool:
        """等待当前播放结束（不超过 timeout_sec），用于顺序播报避免截断上一句。"""
        if not self.play_audio:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while time.monotonic() < deadline:
            remaining = self._speaking_until - time.monotonic()
            if remaining <= 0.0:
                return True
            time.sleep(min(0.05, remaining))
        return time.monotonic() >= self._speaking_until

    def recent_texts(self, window_sec: float = 8.0) -> list[str]:
        """最近 window_sec 秒内播报过的文本（用于回声过滤）。"""
        now = time.monotonic()
        return [text for ts, text in list(self._recent_texts) if now - ts <= window_sec]

    @staticmethod
    def _wav_duration_sec(path: Path) -> float:
        try:
            with wave.open(str(path), "rb") as w:
                rate = w.getframerate() or 16000
                return w.getnframes() / float(rate)
        except Exception:
            return 0.0

    def find_cached_audio(self, cache_key: str | None) -> Path | None:
        if not cache_key:
            return None
        candidates = self._cache_files.get(cache_key)
        if candidates is None or not all(p.exists() for p in candidates):
            found: list[Path] = []
            for ext in (".wav", ".mp3"):
                base = self.cache_dir / f"{cache_key}{ext}"
                if base.exists():
                    found.append(base)
                # 同一预警的多条预录变体（xxx_v1.wav / xxx_v2.wav），按轮询播放避免每次都同一句
                found.extend(sorted(self.cache_dir.glob(f"{cache_key}_v*{ext}")))
            candidates = found
            self._cache_files[cache_key] = candidates
        if not candidates:
            return None
        idx = self._cache_turn.get(cache_key, 0)
        self._cache_turn[cache_key] = idx + 1
        chosen = candidates[idx % len(candidates)]
        if chosen.suffix.lower() == ".wav" and chosen not in self._cache_validated:
            ensure_wav_file_valid(chosen)
            self._cache_validated.add(chosen)
        return chosen

    def cancel_current(self) -> int:
        """打断当前正在播放的语音并递增播放代次，返回最新代次。"""
        with self._play_lock:
            self._play_gen += 1
            self._speaking_until = 0.0
            if sys.platform == "win32":
                try:
                    import winsound

                    winsound.PlaySound(None, winsound.SND_PURGE)
                except Exception:
                    pass
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                self._proc = None
            return self._play_gen

    def current_generation(self) -> int:
        with self._play_lock:
            return self._play_gen

    def _urlopen(self, url_or_req: str | urllib.request.Request, retries: int = 1) -> Any:
        """对百炼接口偶发 5xx/429/网络抖动做一次短退避重试，避免单次失败直接静音。"""
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return urllib.request.urlopen(url_or_req, timeout=self.timeout_sec)
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    raise
                last_exc = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def _request_audio_url(self, text: str, voice_name: str) -> str:
        """调用阿里云百炼 qwen3-tts-flash HTTP API，返回可下载的音频 URL。"""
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
        resp = self._urlopen(req)
        with resp:
            data = json.loads(resp.read().decode("utf-8"))

        audio_url = str((data.get("output") or {}).get("audio", {}).get("url") or "")
        if not audio_url:
            raise RuntimeError(f"百炼 TTS 未返回音频 URL: {data}")
        return audio_url

    def synthesize_to_file(self, text: str, voice_name: str, out_path: Path) -> Path:
        """调用阿里云百炼 qwen3-tts-flash HTTP API 并将音频下载到 out_path。"""
        audio_url = self._request_audio_url(text, voice_name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._urlopen(audio_url) as audio_resp:
            raw = audio_resp.read()
        if out_path.suffix.lower() == ".wav":
            raw = normalize_wav_bytes(raw)
        out_path.write_bytes(raw)
        return out_path

    def _synth_runtime_audio(self, text: str, voice_name: str) -> Path:
        """合成并写入运行期缓存目录，按内容哈希去重，自动推断真实后缀并清理旧文件。"""
        tts_text = sanitize_for_tts(text) or text
        cache_dir = self.cache_dir / "_runtime"
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.md5(f"{self.tts_model}|{voice_name}|{tts_text}".encode("utf-8")).hexdigest()[:20]
        for ext in (".wav", ".mp3", ".ogg", ".flac"):
            existing = cache_dir / f"{digest}{ext}"
            if existing.exists():
                if ext == ".wav":
                    ensure_wav_file_valid(existing)
                return existing

        audio_url = self._request_audio_url(tts_text, voice_name)
        with self._urlopen(audio_url) as audio_resp:
            data = audio_resp.read()
            content_type = audio_resp.headers.get("Content-Type", "") if audio_resp.headers else ""
        ext = detect_audio_ext(data, content_type, audio_url)
        if ext == ".wav":
            data = normalize_wav_bytes(data)
        out_path = cache_dir / f"{digest}{ext}"
        out_path.write_bytes(data)
        self._prune_runtime_cache(cache_dir)
        return out_path

    @staticmethod
    def _prune_runtime_cache(cache_dir: Path, keep: int = RUNTIME_CACHE_KEEP) -> None:
        """只清理运行期缓存目录内超出上限的最旧音频文件，避免临时音频无限堆积。"""
        try:
            files = sorted(
                (p for p in cache_dir.iterdir() if p.is_file() and p.suffix in {".wav", ".mp3", ".ogg", ".flac"}),
                key=lambda p: p.stat().st_mtime,
            )
        except OSError:
            return
        for stale in files[:-keep] if len(files) > keep else []:
            try:
                stale.unlink()
            except OSError:
                pass

    def build_segmented_p0_audio(self, persona_id: str, event_name: str, entity: str = "") -> Path | None:
        """尝试用本地预录片段（提示音 + 句头 + 实体名 + 句尾）毫秒级拼接 P0 语音。"""
        clean_ent = str(entity or "").replace("对面", "").replace("*", "").replace("＊", "").strip()
        if not clean_ent or "号" in clean_ent:
            return None
        prefix = self.cache_dir / "prefixes" / f"{persona_id}_{event_name}_head.wav"
        ent_file = self.cache_dir / "entities" / f"{persona_id}_{clean_ent}.wav"
        suffix = self.cache_dir / "suffixes" / f"{persona_id}_{event_name}_tail.wav"
        if not (prefix.exists() and ent_file.exists() and suffix.exists()):
            return None
        chime = ensure_alert_chime(self.cache_dir / ALERT_CHIME_FILENAME)
        out_dir = self.cache_dir / "_runtime"
        digest = hashlib.md5(f"seg|{persona_id}|{event_name}|{clean_ent}".encode("utf-8")).hexdigest()[:16]
        out_path = out_dir / f"seg_{digest}.wav"
        if out_path.exists() and out_path.stat().st_size > 100:
            return out_path
        raw = concat_wav_segments([chime, prefix, ent_file, suffix], out_path=out_path)
        return out_path if raw else None

    def play_alert_chime(self) -> bool:
        """秒播极短本地预警提示音，立刻建立危险条件反射（不覆盖文本记录）。"""
        if not self.play_audio:
            return False
        chime_path = ensure_alert_chime(self.cache_dir / ALERT_CHIME_FILENAME)
        with self._play_lock:
            gen = self._play_gen
        self._play_file(chime_path, expected_gen=gen)
        return True

    def speak(
        self,
        output: PersonaOutput,
        voice_name: str = "Dylan",
        *,
        expected_gen: int | None = None,
        skip_cache: bool = False,
        interrupt: bool = True,
    ) -> str:
        """输出一条语音指令，并返回实际走过的通道标签。

        - `interrupt=True`（默认）：立刻打断当前正在播放的语音（适合 P0 抢占/用户主动提问）；
        - `interrupt=False`：若当前有语音正在播，先温和等待最多 4 秒再播放，避免两条普通播报互相截断；
        - 若传入 `expected_gen` 且期间发生过 `cancel_current()`，则跳过播放（返回 "stale"），
          防止慢返回的旧 LLM/TTS 音频反向打断新 P0 预警或用户提问回复。
        """
        with self._play_lock:
            if expected_gen is not None and expected_gen != self._play_gen:
                return "stale"
            gen = self._play_gen if expected_gen is None else expected_gen
        self._recent_texts.append((time.monotonic(), output.text))
        cached = None if skip_cache else self.find_cached_audio(output.cache_key)
        if cached is not None:
            self.cache_hits += 1
            print(f"[TTS:CACHE][{output.emotion}][P{int(output.priority)}] {output.text} ({cached.name})")
            if self.play_audio:
                self._play_file(cached, expected_gen=gen, interrupt=interrupt)
            return "cache"

        if self.backend == "console":
            self.synth_count += 1
            tag = "LLM" if output.used_llm else "TPL"
            print(f"[TTS:{tag}][{output.emotion}][P{int(output.priority)}] {output.text}")
            return "console"

        if self.backend in {"dashscope", "dashscope_http"}:
            self.synth_count += 1
            self._speak_dashscope_http(output, voice_name, expected_gen=gen, interrupt=interrupt)
            return "dashscope_http"

        self.synth_count += 1
        print(f"[TTS:{self.backend}][{output.emotion}][P{int(output.priority)}] {output.text}")
        return self.backend

    def _speak_dashscope_http(
        self,
        output: PersonaOutput,
        voice_name: str,
        *,
        expected_gen: int | None = None,
        interrupt: bool = True,
    ) -> None:
        print(f"[TTS:QWEN3:{voice_name}][{output.emotion}][P{int(output.priority)}] {output.text}")
        if not self.play_audio:
            return
        if not self.api_key:
            print("[TTS:WARN] 未配置 DASHSCOPE_API_KEY，仅打印文本。")
            return

        try:
            audio_path = self._synth_runtime_audio(output.text, voice_name)
            self._play_file(audio_path, expected_gen=expected_gen, interrupt=interrupt)
        except Exception as exc:
            print(f"[TTS:WARN] qwen3-tts-flash 调用失败: {exc}")

    def _play_file(self, audio_path: Path, *, expected_gen: int | None = None, interrupt: bool = True) -> None:
        if not interrupt and self.is_speaking():
            self.wait_until_idle(timeout_sec=4.0)
        with self._play_lock:
            if expected_gen is not None and expected_gen != self._play_gen:
                return
            if interrupt:
                self.cancel_current()
            elif self._proc is not None and self._proc.poll() is not None:
                self._proc = None
            duration = 3.0
            if audio_path.suffix.lower() == ".wav":
                ensure_wav_file_valid(audio_path)
                duration = self._wav_duration_sec(audio_path) or 3.0
            started = False
            # Windows 优先使用标准库 winsound（零外部依赖、支持毫秒级打断 .wav）
            if sys.platform == "win32" and audio_path.suffix.lower() == ".wav":
                try:
                    import winsound

                    winsound.PlaySound(str(audio_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
                    started = True
                except Exception as exc:
                    print(f"[TTS:WARN] winsound 播放失败，尝试回退播放器: {exc}")
            if not started:
                if shutil.which("ffplay"):
                    self._proc = subprocess.Popen(
                        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(audio_path)]
                    )
                    started = True
                elif sys.platform == "darwin" and shutil.which("afplay"):
                    self._proc = subprocess.Popen(["afplay", str(audio_path)])
                    started = True
                else:
                    print(
                        f"[TTS:WARN] 未找到可播放 {audio_path.suffix} 的本地播放器（winsound 仅支持 wav，非 wav 需安装 ffplay），跳过播放: {audio_path}"
                    )
            if started:
                # 播放期间 + 尾音窗口：麦克风丢弃输入，避免自己的播报被录进去当成玩家说话
                self._speaking_until = time.monotonic() + max(0.4, duration) + 0.35
