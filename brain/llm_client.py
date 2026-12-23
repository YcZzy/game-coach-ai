"""云端快 LLM 客户端（纯标准库 urllib 直连 OpenAI 兼容 HTTPS 接口）。

零第三方 SDK 依赖；无 API Key 或未启用时自动回退到本地人设模板/攻略库兜底。
"""

from __future__ import annotations

from collections import deque
import json
import os
import threading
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
        self._lock = threading.RLock()
        self._history_persona_id = persona_manager.current.id
        self._max_history_turns = max(1, int(cfg.get("max_history_turns", 6)))
        self._history: deque[tuple[str, str]] = deque(maxlen=self._max_history_turns)

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
            self._history_persona_id = self.persona_manager.current.id

    def _sync_history_persona(self, persona_id: str) -> None:
        if persona_id != self._history_persona_id:
            self._history.clear()
            self._history_persona_id = persona_id

    @staticmethod
    def _event_grounding_ok(event: GameEvent, content: str) -> bool:
        """校验 LLM 润色后的事件文本是否保留了关键事实实体（防止改错装备/BOSS/英雄名）。"""
        text = content.replace(" ", "")
        data = event.data or {}
        if event.event in {"item_advice", "farm_item_ready"}:
            buy_item = str(data.get("buy_item") or "").replace(" ", "")
            if buy_item:
                # 允许使用 * 后半段简称（如 御魔*青钢枪 -> 青钢枪）
                short = buy_item.split("*")[-1] if "*" in buy_item else buy_item
                if buy_item not in text and short not in text:
                    return False
        if event.event == "boss_upcoming":
            boss_name = str(data.get("boss_name") or "").replace(" ", "")
            if boss_name and boss_name not in text:
                return False
        # 旁观教练不得冒充局内队友英雄说“等我控住/我来开团/我扛着”
        for bad in ("等我控", "等我开", "我来控", "我先手", "我上去扛", "等我技能"):
            if bad in text:
                return False
        return True

    def _chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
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

    @staticmethod
    def infer_qa_emotion(question: str, reply: str = "") -> tuple[str, float]:
        """根据提问与回复语义轻量推断情绪标签，用于驱动桌宠表情与 TTS 语气。"""
        q = str(question or "")
        r = str(reply or "")
        if any(w in q for w in ("连败", "连输", "心态崩", "好难", "打不过", "好累", "打气", "安慰", "好菜", "输惨")):
            return "comfort", 0.75
        if any(w in q for w in ("五杀", "四杀", "三杀", "翻盘", "赢了", "牛逼", "太爽", "超神", "爽爆")):
            return "hyped", 0.85
        if any(w in q for w in ("快跑", "被抓", "贴脸", "残血", "要死了", "救命")):
            return "urgent", 0.85
        if any(w in r for w in ("抱抱", "别气", "稳住心态", "没关系")):
            return "comfort", 0.7
        if any(w in r for w in ("太帅", "漂亮", "厉害")):
            return "hyped", 0.8
        return "calm", 0.6

    def phrase_event(
        self,
        event: GameEvent,
        strategy_hint: str = "",
        *,
        context_summary: str = "",
        recent_lines: list[str] | None = None,
        persona_notes: dict[str, str] | None = None,
    ) -> PersonaOutput:
        """为事件生成播报文本。P0 紧急事件永远优先走零延迟模板/预录缓存。"""
        base_output = self.persona_manager.render_template(event)
        if event.priority == EventPriority.P0_EMERGENCY or not self.enabled:
            return base_output

        profile = self.persona_manager.current
        recent = [str(x).strip() for x in (recent_lines or []) if str(x).strip()][-5:]
        recent_txt = " / ".join(recent) if recent else "无"
        notes_txt = ""
        if persona_notes:
            bits = [f"{k}:{v}" for k, v in list(persona_notes.items())[:4] if v]
            if bits:
                notes_txt = f"玩家偏好：{'；'.join(bits)}\n"
        ctx_line = f"当前局势：{context_summary}\n" if context_summary else ""
        user_prompt = (
            f"游戏：《梦三国 2》娱乐模式\n"
            f"{ctx_line}"
            f"{notes_txt}"
            f"事件：{event.event}\n"
            f"结构化数据：{event.data}\n"
            f"参考攻略：{strategy_hint or '无'}\n"
            f"近期已播报（避免重复开头和句式）：{recent_txt}\n"
            "硬性约束：\n"
            "1. 你是旁观语音教练/陪玩，不是游戏里操作队友英雄的玩家，严禁说“等我控住/我来开团/我先手”。\n"
            "2. 严格依据“结构化数据”“当前局势”和“参考攻略”，严禁编造具体时间、位置（如塔下/野区/草丛）或更换装备/英雄/BOSS名称；若数据中有装备名、金币或倒计时，必须原样保留关键名。\n"
            "3. 若玩家偏好中有“称呼”，可以偶尔自然叫一下；避免复读近期已播报句式。\n"
            "4. 用自然口语说一句短提醒（15-35字，尽量不机械照抄），直接输出播报文本，不要解释、不要加引号。"
        )
        try:
            content = self._chat_completion(profile.system_prompt, user_prompt, max_tokens=72, temperature=0.52)
            if content and self._event_grounding_ok(event, content):
                with self._lock:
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
            prefix = self.persona_manager.next_qa_prefix()
            if not prefix:
                prefix = {
                    "bro": "听我的：",
                    "coach": "建议：",
                    "companion": "我的建议是呀，",
                }.get(profile.id, "")
            fallback_text = f"{prefix}{hints[0]}"
        else:
            fallback_text = self.persona_manager.next_qa_fallback()
            if fallback_text == "先稳住发育，注意小地图。" and not profile.qa_fallbacks:
                fallback_text = {
                    "bro": "这波先稳住补刀看小地图，等会儿有机会再上！",
                    "coach": "当前信息不足，优先保证补刀、视野与自身存活。",
                    "companion": "先稳稳发育看好小地图呀，有危险我会马上喊你哒~",
                }.get(profile.id, fallback_text)

        emotion, intensity = self.infer_qa_emotion(question, fallback_text)
        output = PersonaOutput(
            text=fallback_text,
            emotion=emotion,
            intensity=intensity,
            priority=EventPriority.P2_ADVICE,
            source_event="user_question",
            used_llm=False,
        )
        if not self.enabled:
            return output

        hint_text = "；".join(hints) if hints else "无"
        state_text = (state_summary or "").strip()
        if state_text and state_text != "未知":
            state_rule = (
                "0. 必须严格以“当前状态”为准：若当前不在对局中（城镇大厅/房间等待/选英雄/结算），"
                "先如实说明当前所在界面，不要编造对局内情况；但玩家问英雄出装/加点/技能/装备/版本强度等资料类问题时，"
                "照常按参考攻略回答，不要用“先进对局”推脱。\n"
            )
        else:
            state_rule = (
                "0. 当前未传入界面状态，不要猜测玩家在大厅/选人/对局中，直接针对问题和参考攻略回答即可。\n"
            )
        user_prompt = (
            f"游戏：《梦三国 2》娱乐模式\n"
            f"当前状态：{state_text or '未提供'}\n"
            f"参考攻略：{hint_text}\n"
            f"玩家提问：{question}\n"
            "要求：\n"
            f"{state_rule}"
            "1. 必须严格遵守参考攻略里的动作方向与结论（例如说站小兵后面就绝不能说别站小兵后面），严禁反转或编造数值。\n"
            "2. 像熟人开黑聊天一样自然回答（口语顺滑、有语气词和人情味，别像念说明书），适合语音播报（尽量 1-2 句、不超过 48 字），不要解释、不要加引号。"
        )
        with self._lock:
            self._sync_history_persona(profile.id)
            history_msgs: list[dict[str, str]] = []
            for q, a in self._history:
                history_msgs.append({"role": "user", "content": q})
                history_msgs.append({"role": "assistant", "content": a})
        try:
            content = self._chat_completion(
                profile.system_prompt,
                user_prompt,
                max_tokens=110,
                temperature=0.72,
                history=history_msgs,
            )
            if content:
                with self._lock:
                    self._sync_history_persona(profile.id)
                    self.call_count += 1
                    self._history.append((question, content))
                output.text = content
                output.emotion, output.intensity = self.infer_qa_emotion(question, content)
                output.used_llm = True
        except Exception:
            pass
        return output

    def recommend_draft(
        self,
        draft_summary: str,
        available: list[str],
        fallback_text: str = "",
        knowledge_text: str = "",
    ) -> PersonaOutput:
        """选英雄阶段推荐英雄：只能从 available（头像亮着可选）里挑，结合缺位与敌方阵容。"""
        output = PersonaOutput(
            text=fallback_text or "选人阶段，我看看阵容再给你推荐。",
            emotion="focus",
            intensity=0.7,
            priority=EventPriority.P2_ADVICE,
            source_event="draft_advice",
            used_llm=False,
        )
        avail = [str(x).strip() for x in (available or []) if str(x).strip()]
        if not self.enabled or not avail:
            return output

        profile = self.persona_manager.current
        avail_set = set(avail)
        user_prompt = (
            "游戏：《梦三国 2》娱乐模式（选英雄阶段）\n"
            f"当前状态：{draft_summary}\n"
            f"可选英雄名单（头像亮着，只能从这里选）：{'、'.join(avail)}\n"
            f"英雄要点参考：{knowledge_text or '无'}\n"
            "任务：根据我方已选英雄判断阵容缺什么位置（优势路/中路/劣势路/打野/辅助游走），"
            "再结合敌方已选英雄的克制/搭配关系，从上面的可选英雄名单里推荐 1 个首选和 1 个备选。\n"
            "硬性要求：\n"
            "1. 首选和备选都必须是“可选英雄名单”里的英雄原名，绝不能推荐名单外、已禁用、已暗掉或已被选的英雄；\n"
            "2. reason 用一句不超过 22 字的中文口语说明理由，要点明缺的位置或要针对的对面英雄；\n"
            "3. 只输出一行 JSON，不要代码块、不要多余文字：{\"pick\":\"首选英雄名\",\"alt\":\"备选英雄名或空\",\"reason\":\"理由\"}"
        )
        try:
            content = self._chat_completion(profile.system_prompt, user_prompt, max_tokens=120, temperature=0.5)
        except Exception:
            return output
        if not content:
            return output

        import re as _re

        raw = content.strip()
        raw = _re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw)
        data = None
        try:
            data = json.loads(raw)
        except Exception:
            m = _re.search(r"\{.*\}", raw, _re.S)
            if m:
                try:
                    data = json.loads(m.group(0))
                except Exception:
                    data = None
        if not isinstance(data, dict):
            return output

        def _valid(name: Any) -> str:
            nm = str(name or "").replace("＊", "*").replace(" ", "").strip()
            return nm if nm in avail_set else ""

        pick = _valid(data.get("pick"))
        if not pick:
            # 宽松兜底：模型给的 pick 里包含某个可选英雄名（如“夏侯渊(首选)”）
            raw_pick = str(data.get("pick") or "")
            pick = next((a for a in avail if a and a in raw_pick), "")
        if not pick:
            return output
        alt = _valid(data.get("alt"))
        if alt == pick:
            alt = ""
        reason = str(data.get("reason") or "").replace("\n", " ").strip().strip("。！!")
        reason = _re.sub(r"[\"“”]", "", reason)[:30]
        parts = [pick]
        if reason:
            parts.append(reason)
        text = f"{'，'.join(parts)}！"
        if alt:
            text += f"备选{alt}。"
        output.text = text
        output.used_llm = True
        with self._lock:
            self.call_count += 1
        return output

    def summarize_match(
        self,
        *,
        hero: str,
        kills: int,
        deaths: int,
        assists: int,
        result: str,
        gank_warnings: int,
        deaths_after_warning: int,
        boss_alerts: int,
        base_output: PersonaOutput,
        trend_context: str = "",
        key_items: str = "",
    ) -> PersonaOutput:
        """用快 LLM 结合历史趋势润色赛后复盘，保留准确 KDA 与英雄名；离线/失败自动回退模板。"""
        if not self.enabled:
            return base_output
        profile = self.persona_manager.current
        kda = f"{kills}/{deaths}/{assists}"
        user_prompt = (
            "游戏：《梦三国 2》娱乐模式（对局刚结束，赛后复盘）\n"
            f"英雄：{hero or '未知英雄'}\n"
            f"战绩：{kda}（胜负：{result}）\n"
            f"防抓预警：{gank_warnings} 次，预警后阵亡：{deaths_after_warning} 次，BOSS提醒：{boss_alerts} 次\n"
            f"关键装：{key_items or '未记录'}\n"
            f"历史趋势参考：{trend_context or '无'}\n"
            "要求：\n"
            f"1. 必须原样保留英雄名“{hero or '未知英雄'}”和 KDA“{kda}”，严禁编造不存在的数据或局内画面细节；\n"
            "2. 结合胜负和历史趋势给一句像真人开黑朋友的赛后复盘+下局小建议（30-65字），有温度不机械，直接输出播报文本。"
        )
        try:
            content = self._chat_completion(profile.system_prompt, user_prompt, max_tokens=140, temperature=0.65)
            cleaned = (content or "").strip().strip('"“”')
            if cleaned and kda in cleaned and (not hero or hero == "未知英雄" or hero in cleaned):
                with self._lock:
                    self.call_count += 1
                base_output.text = cleaned
                base_output.used_llm = True
        except Exception:
            pass
        return base_output
