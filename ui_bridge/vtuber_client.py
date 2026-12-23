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
import threading
import time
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

    def recv(self, timeout: float = 0.5) -> bytes:
        """后台读线程消费服务端推送（音频/表情帧），防止接收缓冲堆积导致服务端阻塞。"""
        self._sock.settimeout(timeout)
        try:
            data = self._sock.recv(4096)
        except socket.timeout as exc:
            raise TimeoutError("ws recv timeout") from exc
        if not data:
            raise ConnectionError("WebSocket 连接已关闭")
        return data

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
        reconnect_interval_sec: float = 10.0,
    ) -> None:
        self.enabled = enabled
        self.ws_url = ws_url
        self.protocol_mode = protocol_mode if protocol_mode in {"open_llm_vtuber", "generic"} else "open_llm_vtuber"
        self.reconnect_interval_sec = max(0.0, float(reconnect_interval_sec))
        self.window_mode = "desktop_companion"
        self.connected = False
        self.history: list[BridgeMessage] = []
        self._max_history = 200
        self._ws: Any = None
        self._next_connect_ts = 0.0
        self._reader_stop = threading.Event()
        self._reader: threading.Thread | None = None
        self._lock = threading.RLock()
        # 内置桌宠/其它本地订阅者：不依赖外部 WebSocket 服务，桥接消息照常送达
        self._listeners: list[Any] = []

    def add_listener(self, callback: Any) -> None:
        """注册本地消息监听器：callback(msg_type: str, payload: dict) -> None。"""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def connect(self) -> bool:
        """连接 WebSocket 服务（优先 websockets 库，其次内置纯标准库 ws:// 客户端）。

        连接失败后按 reconnect_interval_sec 节流重试，避免桌宠服务未启动时每条消息都阻塞 3 秒。
        """
        if not self.enabled:
            return False
        with self._lock:
            now = time.monotonic()
            if now < self._next_connect_ts:
                return False
            try:
                from websockets.sync.client import connect as ws_connect

                self._ws = ws_connect(self.ws_url, open_timeout=1.5)
                self.connected = True
                self._next_connect_ts = 0.0
                self._start_reader()
                return True
            except ImportError:
                pass
            except Exception:
                self._ws = None
                self.connected = False
                self._next_connect_ts = now + self.reconnect_interval_sec
                return False

            try:
                self._ws = _MinimalWsClient(self.ws_url, timeout=1.5)
                self.connected = True
                self._next_connect_ts = 0.0
                self._start_reader()
                return True
            except Exception:
                self._ws = None
                self.connected = False
                self._next_connect_ts = now + self.reconnect_interval_sec
                return False

    def _start_reader(self) -> None:
        old = self._reader
        if old is not None and old.is_alive():
            self._reader_stop.set()
            old.join(timeout=1.0)
        self._reader_stop = threading.Event()
        stop_event = self._reader_stop
        ws = self._ws
        self._reader = threading.Thread(
            target=self._reader_loop, args=(ws, stop_event), name="vtuber-ws-reader", daemon=True
        )
        self._reader.start()

    def _reader_loop(self, ws: Any, stop_event: threading.Event) -> None:
        """持续消费服务端下行帧并丢弃，避免 TCP 接收缓冲填满后阻塞服务端。"""
        while not stop_event.is_set() and ws is not None:
            try:
                ws.recv(timeout=0.5)
            except TimeoutError:
                continue
            except Exception:
                break
        with self._lock:
            if ws is self._ws and not stop_event.is_set():
                self.connected = False

    def ensure_connected(self) -> bool:
        with self._lock:
            if self.connected and self._ws is not None:
                return True
        return self.connect()

    def disconnect(self) -> None:
        with self._lock:
            self._reader_stop.set()
            ws = self._ws
            self._ws = None
            reader = self._reader
            self._reader = None
            self.connected = False
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if reader is not None and reader.is_alive():
            reader.join(timeout=1.0)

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
        with self._lock:
            self.history.append(msg)
            if len(self.history) > self._max_history:
                del self.history[: len(self.history) - self._max_history]
            listeners = list(self._listeners)

        for listener in listeners:
            try:
                listener(msg_type, payload)
            except Exception:
                pass

        if self.enabled and self.ensure_connected():
            send_failed = False
            with self._lock:
                ws = self._ws
                if ws is not None:
                    try:
                        ws.send(msg.to_json())
                    except Exception:
                        send_failed = True
            if send_failed:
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

    def sync_status(
        self,
        *,
        screen_label: str = "",
        muted: bool = False,
        verbosity: str = "full",
        timer_text: str = "",
        ram_mb: float = 0.0,
    ) -> BridgeMessage:
        """同步紧凑状态栏信息（界面/静音/密度/动态计时/内存）给桌宠。"""
        return self._emit(
            "status_update",
            {
                "screen": screen_label,
                "muted": bool(muted),
                "verbosity": str(verbosity),
                "timer": str(timer_text),
                "ram_mb": round(float(ram_mb), 1),
            },
        )

    def sync_highlight(self, event_type: str, text: str) -> BridgeMessage:
        """推送鹅次元风格“高光时刻”卡片与喝彩动效。"""
        return self._emit(
            "highlight",
            {"event_type": str(event_type), "text": str(text)},
        )

    def sync_mic_state(self, state: str) -> BridgeMessage:
        """同步麦克风状态：idle | listening | thinking。"""
        return self._emit("mic_state", {"state": str(state)})

    def sync_pet_visibility(self, collapsed: bool) -> BridgeMessage:
        """折叠或展开桌宠（对局不想遮挡时一键收起）。"""
        return self._emit("pet_visibility", {"collapsed": bool(collapsed)})
