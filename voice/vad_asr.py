"""免提语音输入与自然打断接口骨架（Phase 2 接入 Silero VAD + SenseVoice）。"""

from __future__ import annotations

from collections.abc import Callable


class VoiceInputController:
    """监听玩家说话并在开口瞬间触发打断回调。"""

    def __init__(
        self,
        on_interrupt: Callable[[], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
    ) -> None:
        self.on_interrupt = on_interrupt
        self.on_transcript = on_transcript
        self.running = False

    def simulate_user_speech(self, text: str) -> None:
        """用于测试免提打断与提问链路。"""
        if self.on_interrupt:
            self.on_interrupt()
        if self.on_transcript:
            self.on_transcript(text)
