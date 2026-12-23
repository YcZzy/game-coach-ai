"""对局内轻量化透明微 HUD 状态条（纯标准库，可挂载到 VtuberBridgeClient）。

设计原则：
- 对局中不遮挡右下角英雄信息/装备栏/商店区；
- 只维持极紧凑的单行状态快照（倒计时胶囊 + 推荐装 + 静音/麦克风点 + 极短字幕）；
- 无 GUI 或非 Windows 环境可作为纯状态模型运行，便于单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class MicroHudState:
    visible: bool = False
    screen: str = "待机"
    timer_text: str = ""
    recommended_item: str = ""
    subtitle: str = ""
    mic_state: str = "idle"
    muted: bool = False
    verbosity: str = "full"

    def compact_line(self) -> str:
        parts = [self.screen]
        if self.muted:
            parts.append("静音")
        elif self.timer_text:
            parts.append(self.timer_text)
        if self.recommended_item:
            parts.append(f"推荐:{self.recommended_item}")
        if self.subtitle:
            parts.append(self.subtitle[:20])
        return " | ".join(p for p in parts if p)


class MicroHudModel:
    """消费 VtuberBridgeClient 广播消息并维持对局内紧凑微 HUD 状态。"""

    def __init__(self) -> None:
        self.state = MicroHudState()

    def handle(self, msg_type: str, payload: dict[str, Any]) -> None:
        if msg_type == "window_mode":
            self.state.visible = str(payload.get("mode", "")) == "in_game_minimal"
        elif msg_type == "status_update":
            self.state.screen = str(payload.get("screen", self.state.screen))[:6]
            self.state.muted = bool(payload.get("muted", False))
            self.state.verbosity = str(payload.get("verbosity", self.state.verbosity))
            self.state.timer_text = str(payload.get("timer", ""))[:14]
        elif msg_type == "mic_state":
            self.state.mic_state = str(payload.get("state", "idle"))
        elif msg_type == "speak":
            src = str(payload.get("source_event", ""))
            txt = str(payload.get("text", "")).strip()
            if src in {"item_advice", "farm_item_ready"}:
                self.state.recommended_item = txt[:16]
            self.state.subtitle = txt[:24]
        elif msg_type == "pet_visibility":
            self.state.visible = not bool(payload.get("collapsed", False))
        elif msg_type == "interrupt":
            self.state.subtitle = ""
