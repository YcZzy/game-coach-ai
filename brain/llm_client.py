"""云端快 LLM 客户端（纯标准库 urllib 直连 OpenAI 兼容 HTTPS 接口）。

零第三方 SDK 依赖；无 API Key 或未启用时自动回退到本地人设模板/攻略库兜底。
"""

from __future__ import annotations

import json
import os
from typing import Any
import urllib.error
import urllib.request

from brain.persona_manager import PersonaManager
from core.events import EventPriority, GameEvent, PersonaOutput


class FastLlmClient:
    """将结构化事件润色为带人设语气的短句，并支持自由问答。"""

    def __init__(self, llm_config: dict[str, Any] | None, persona_manager: PersonaManager) -> None:
        cfg = llm_config or {}
        self.api_key = str(cfg.get("api_key") or os.environ.get("DASHSCOPE_API_KEY", ""))
        self.enabled = bool(cfg.get("enabled", False)) and bool(self.api_key)
        self.base_url = str(cfg.get("base_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
        self.model = str(cfg.get("model") or "qwen-flash")
        self.timeout_sec = float(cfg.get("timeout_sec", 8.0))
        self.persona_manager = persona_manager
        self.call_count = 0

    def _chat_completion(self, system_prompt: str, user_prompt: str, max_tokens: int, temperature: float) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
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
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content") or "").strip()

    def phrase_event(self, event: GameEvent, strategy_hint: str = "") -> PersonaOutput:
        """为事件生成播报文本。P0 紧急事件永远优先走零延迟模板/预录缓存。"""
        base_output = self.persona_manager.render_template(event)
        if event.priority == EventPriority.P0_EMERGENCY or not self.enabled:
            return base_output

        profile = self.persona_manager.current
        user_prompt = (
            f"游戏：《梦三国 2》娱乐模式\n"
            f"事件：{event.event}\n"
            f"结构化数据：{event.data}\n"
            f"参考攻略：{strategy_hint or '无'}\n"
            "请直接输出一句适合语音播报的短话，不要解释、不要加引号。"
        )
        try:
            content = self._chat_completion(profile.system_prompt, user_prompt, max_tokens=60, temperature=0.7)
            if content:
                self.call_count += 1
                base_output.text = content
                base_output.used_llm = True
        except Exception:
            # 云端超时或异常时无缝降级回本地模板，绝不打断游戏体验
            pass
        return base_output

    def answer_question(
        self,
        question: str,
        strategy_hints: list[str] | None = None,
        state_summary: str = "",
    ) -> PersonaOutput:
        """回答玩家对局中的自由提问（结合攻略库与当前状态）。"""
        hints = [h for h in (strategy_hints or []) if h]
        profile = self.persona_manager.current

        if hints:
            prefix = {
                "bro": "听我的：",
                "coach": "建议：",
                "companion": "我的建议是呀，",
            }.get(profile.id, "")
            fallback_text = f"{prefix}{hints[0]}"
        else:
            fallback_text = {
                "bro": "这波先稳住补刀看小地图，等会儿有机会再上！",
                "coach": "当前信息不足，优先保证补刀、视野与自身存活。",
                "companion": "先稳稳发育看好小地图呀，有危险我会马上喊你哒~",
            }.get(profile.id, "先稳住发育，注意小地图。")

        output = PersonaOutput(
            text=fallback_text,
            emotion="calm",
            intensity=0.6,
            priority=EventPriority.P2_ADVICE,
            source_event="user_question",
            used_llm=False,
        )
        if not self.enabled:
            return output

        hint_text = "；".join(hints) if hints else "无"
        user_prompt = (
            f"游戏：《梦三国 2》娱乐模式\n"
            f"当前对局状态：{state_summary or '未知'}\n"
            f"参考攻略：{hint_text}\n"
            f"玩家提问：{question}\n"
            "要求：\n"
            "1. 必须严格遵守参考攻略里的动作方向与结论（例如说站小兵后面就绝不能说别站小兵后面），严禁反转或编造数值。\n"
            "2. 用一句适合语音播报的简短口语回答（不超过 35 字），不要解释、不要加引号。"
        )
        try:
            content = self._chat_completion(profile.system_prompt, user_prompt, max_tokens=80, temperature=0.6)
            if content:
                self.call_count += 1
                output.text = content
                output.used_llm = True
        except Exception:
            pass
        return output
