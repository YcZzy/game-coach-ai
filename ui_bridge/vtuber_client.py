"""Open-LLM-VTuber / Live2D 桌宠桥接客户端。

通过统一 JSON 消息解耦后端战术教练与前端桌宠外壳：
- 非对局：desktop_companion（正常桌面陪伴）
- 对局中：in_game_minimal（贴边缩放 + 鼠标穿透，避免遮挡视野）
- 播报时：同步推送文本、情绪标签、强度，驱动口型和表情
- 打断时：推送 interrupt 信号立即停止当前口型与播报

未启用 WebSocket 服务时优雅记录日志/内存事件，不阻塞核心战术流程。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any

from core.events import GamePhase, PersonaOutput


@dataclass(slots=True)
class BridgeMessage:
    type: str
    payload: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class VtuberBridgeClient:
    """面向 Open-LLM-VTuber 的轻量桥接器。"""

    def __init__(self, enabled: bool = False, ws_url: str = "ws://127.0.0.1:12393/client-ws") -> None:
        self.enabled = enabled
        self.ws_url = ws_url
        self.window_mode = "desktop_companion"
        self.history: list[BridgeMessage] = []

    def _emit(self, msg_type: str, payload: dict[str, Any]) -> BridgeMessage:
        msg = BridgeMessage(type=msg_type, payload=payload)
        self.history.append(msg)
        if self.enabled:
            # Phase 3 接入真实 websockets 长连接发送
            print(f"[UI_BRIDGE:{msg_type}] {msg.to_json()}")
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
