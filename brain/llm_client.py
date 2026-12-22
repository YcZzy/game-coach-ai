"""云端快 LLM 客户端（OpenAI 兼容接口：Qwen-Flash / 豆包 / DeepSeek）。

无 API Key 或未启用时自动回退到本地人设模板，保证内测零配置可直接跑通。
"""

from __future__ import annotations

from typing import Any

from brain.persona_manager import PersonaManager
from core.events import EventPriority, GameEvent, PersonaOutput


class FastLlmClient:
    """将结构化事件润色为带人设语气的短句。"""

    def __init__(self, llm_config: dict[str, Any] | None, persona_manager: PersonaManager) -> None:
        cfg = llm_config or {}
        self.enabled = bool(cfg.get("enabled", False)) and bool(cfg.get("api_key"))
        self.base_url = str(cfg.get("base_url", ""))
        self.api_key = str(cfg.get("api_key", ""))
        self.model = str(cfg.get("model", "qwen-turbo"))
        self.timeout_sec = float(cfg.get("timeout_sec", 5.0))
        self.persona_manager = persona_manager
        self._client: Any = None
        self.call_count = 0

    def _ensure_client(self) -> Any:
        if not self.enabled:
            return None
        if self._client is None:
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url or None, timeout=self.timeout_sec)
            except ImportError:
                return None
        return self._client

    def phrase_event(self, event: GameEvent, strategy_hint: str = "") -> PersonaOutput:
        """为事件生成播报文本。P0 紧急事件永远优先走零延迟模板/预录缓存。"""
        base_output = self.persona_manager.render_template(event)
        if event.priority == EventPriority.P0_EMERGENCY or not self.enabled:
            return base_output

        client = self._ensure_client()
        if client is None:
            return base_output

        profile = self.persona_manager.current
        user_prompt = (
            f"游戏：{event.game}\n"
            f"事件：{event.event}\n"
            f"结构化数据：{event.data}\n"
            f"参考攻略：{strategy_hint or '无'}\n"
            "请直接输出一句适合语音播报的短话，不要解释、不要加引号。"
        )
        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": profile.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=60,
                temperature=0.7,
            )
            content = (resp.choices[0].message.content or "").strip()
            if content:
                self.call_count += 1
                base_output.text = content
                base_output.used_llm = True
        except Exception:
            # 云端超时或异常时无缝降级回本地模板，绝不打断游戏体验
            pass
        return base_output
