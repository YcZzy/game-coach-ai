"""Open-LLM-VTuber / Live2D 桌宠 WebSocket 桥接客户端。

支持两种协议模式（protocol_mode）：
1. "open_llm_vtuber"：严格对齐 Open-LLM-VTuber 官方 `/client-ws` 协议
   - 播报/输入文本：{"type": "text-input", "text": "..."}
   - 打断信号：{"type": "interrupt-signal", "text": "..."}
2. "generic"：统一扩展事件协议（适合自研/内置桌宠前端）
   - 窗口模式切换：{"type": "window_mode", "payload": {...}}
   - 人设切换：{"type": "persona_change", "payload": {...}}
   - 播报+情绪：{"type": "speak", "payload": {...}}
   - 打断信号：{"type": "interrupt", "payload": {...}}

连接层优先使用已安装的 `websockets`；未安装时使用纯标准库 RFC6455 最小客户端直连 `ws://`。
未启用或连接失败时优雅降级并保留 `history`，绝不阻塞核心游戏逻辑。
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
import socket
import struct
from typing import Any
from urllib.parse import urlparse

from core.events import GamePhase, PersonaOutput

_WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class _MinimalWsClient:
    """纯标准库最小 RFC6455 WebSocket 文本帧客户端（仅支持 ws://）。"""

    def __init__(self, url: str, timeout: float = 3.0) -> None:
        parsed = urlparse(url)
        if parsed.scheme != "ws":
            raise ValueError("内置最小 WebSocket 仅支持 ws://，使用 wss:// 请安装 websockets")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(handshake.encode("ascii"))
        resp = sock.recv(4096).decode("ascii", errors="ignore")
        expected_accept = base64.b64encode(hashlib.sha1((key + _WS_MAGIC).encode("ascii")).digest()).decode("ascii")
        if "101" not in resp.splitlines()[0] or expected_accept not in resp:
            sock.close()
            raise ConnectionError("WebSocket 握手失败")
        self._sock = sock

    def send(self, text: str) -> None:
        payload = text.encode("utf-8")
        length = len(payload)
        mask_key = os.urandom(4)
        header = bytearray([0x81])  # FIN=1, text frame
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


@dataclass(slots=True)
class BridgeMessage:
    type: str
    payload: dict[str, Any]
    wire: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(self.wire, ensure_ascii=False)


class VtuberBridgeClient:
    """面向 Open-LLM-VTuber 的轻量桥接器。"""

    def __init__(
        self,
        enabled: bool = False,
        ws_url: str = "ws://127.0.0.1:12393/client-ws",
        protocol_mode: str = "open_llm_vtuber",
    ) -> None:
        self.enabled = enabled
        self.ws_url = ws_url
        self.protocol_mode = protocol_mode if protocol_mode in {"open_llm_vtuber", "generic"} else "open_llm_vtuber"
        self.window_mode = "desktop_companion"
        self.connected = False
        self.history: list[BridgeMessage] = []
        self._ws: Any = None

    def connect(self) -> bool:
        """连接 WebSocket 服务（优先 websockets 库，其次内置纯标准库 ws:// 客户端）。"""
        if not self.enabled:
            return False
        try:
            from websockets.sync.client import connect as ws_connect

            self._ws = ws_connect(self.ws_url, open_timeout=3)
            self.connected = True
            return True
        except ImportError:
            pass
        except Exception:
            self._ws = None
            self.connected = False
            return False

        try:
            self._ws = _MinimalWsClient(self.ws_url, timeout=3.0)
            self.connected = True
            return True
        except Exception:
            self._ws = None
            self.connected = False
            return False

    def ensure_connected(self) -> bool:
        if self.connected and self._ws is not None:
            return True
        return self.connect()

    def disconnect(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None
        self.connected = False

    def _build_wire_message(self, msg_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.protocol_mode == "open_llm_vtuber":
            if msg_type == "speak":
                return {"type": "text-input", "text": str(payload.get("text", ""))}
            if msg_type == "interrupt":
                return {"type": "interrupt-signal", "text": str(payload.get("reason", "interrupt"))}
            return {"type": msg_type, **payload}
        return {"type": msg_type, "payload": payload}

    def _emit(self, msg_type: str, payload: dict[str, Any]) -> BridgeMessage:
        wire = self._build_wire_message(msg_type, payload)
        msg = BridgeMessage(type=msg_type, payload=payload, wire=wire)
        self.history.append(msg)

        if self.enabled and self.ensure_connected() and self._ws is not None:
            try:
                self._ws.send(msg.to_json())
            except Exception:
                self.disconnect()
        elif self.enabled:
            print(f"[UI_BRIDGE:{self.protocol_mode}:{msg_type}] {msg.to_json()}")
        return msg

    def sync_phase(self, phase: GamePhase) -> BridgeMessage:
        """根据对局阶段自动切换桌宠窗口模式。"""
        target = "in_game_minimal" if phase == GamePhase.IN_GAME else "desktop_companion"
        self.window_mode = target
        return self._emit(
            "window_mode",
            {
                "phase": phase.value,
                "mode": target,
                "click_through": target == "in_game_minimal",
            },
        )

    def sync_persona(self, persona_id: str, persona_name: str, voice_name: str) -> BridgeMessage:
        """人设切换时同步通知桌宠外壳。"""
        return self._emit(
            "persona_change",
            {"id": persona_id, "name": persona_name, "voice": voice_name},
        )

    def push_speech(self, output: PersonaOutput) -> BridgeMessage:
        """推送播报文本与情绪参数以驱动 Live2D 表情和口型。"""
        return self._emit(
            "speak",
            {
                "text": output.text,
                "emotion": output.emotion,
                "intensity": output.intensity,
                "priority": int(output.priority),
                "source_event": output.source_event,
            },
        )

    def push_interrupt(self) -> BridgeMessage:
        """通知桌宠立即停止当前动作与语音。"""
        return self._emit("interrupt", {"reason": "p0_or_user_speech"})
