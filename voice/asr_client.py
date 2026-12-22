"""纯标准库 HTTP 直连阿里云百炼 ASR（语音转文字）客户端。

零重型 SDK 依赖，复用 DASHSCOPE_API_KEY / llm.api_key。
默认使用兼容的多模态音频输入接口（支持 base64 WAV data URL）。
"""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Any
import urllib.request
import wave


def pcm_to_wav_bytes(pcm_s16le: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """将 16-bit 小端 PCM 字节流封装为标准 WAV 字节流（纯标准库）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16le)
    return buf.getvalue()


class DashScopeAsrClient:
    """面向阿里云百炼的轻量 ASR 转写客户端。"""

    def __init__(self, asr_config: dict[str, Any] | None = None, fallback_api_key: str = "") -> None:
        cfg = asr_config or {}
        self.api_key = str(cfg.get("api_key") or fallback_api_key or os.environ.get("DASHSCOPE_API_KEY", ""))
        self.enabled = bool(cfg.get("enabled", False)) and bool(self.api_key)
        self.base_url = str(cfg.get("base_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
        self.model = str(cfg.get("model") or "qwen-audio-3.0-asr-flash")
        self.timeout_sec = float(cfg.get("timeout_sec", 10.0))

    def transcribe_wav(self, wav_bytes: bytes) -> str:
        """将内存中的 WAV 字节流转写为中文文本。未启用或无 Key 时返回空字符串。"""
        if not self.enabled or not wav_bytes:
            return ""
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": f"data:audio/wav;base64,{b64}",
                                    "format": "wav",
                                },
                            },
                            {"type": "text", "text": "请逐字转写这段中文语音，不要加解释或多余标点。"},
                        ],
                    }
                ],
                "max_tokens": 120,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                return ""
            return str((choices[0].get("message") or {}).get("content") or "").strip()
        except Exception as exc:
            print(f"[ASR:WARN] 云端转写失败: {exc}")
            return ""
