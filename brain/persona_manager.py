"""人设管理器：加载 bro / coach / companion 三套人设并提供模板渲染与情感映射。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.events import EventPriority, GameEvent, PersonaOutput
from core.yaml_loader import load_yaml_file

PERSONAS_DIR = Path(__file__).with_name("personas")


@dataclass
class PersonaProfile:
    id: str
    name: str
    voice: str
    system_prompt: str
    templates: dict[str, str]
    cosyvoice_voice: str = "longxiaochun"


class PersonaManager:
    """管理人设加载、切换及确定性模板兜底渲染。"""

    def __init__(self, personas_dir: Path | None = None, default_persona: str = "bro") -> None:
        self._dir = personas_dir or PERSONAS_DIR
        self._profiles: dict[str, PersonaProfile] = {}
        self._load_all()
        self._current_id = default_persona if default_persona in self._profiles else next(iter(self._profiles))

    def _load_all(self) -> None:
        for path in sorted(self._dir.glob("*.yaml")):
            data = load_yaml_file(path)
            pid = str(data.get("id", path.stem))
            self._profiles[pid] = PersonaProfile(
                id=pid,
                name=str(data.get("name", pid)),
                voice=str(data.get("voice", "zh-CN-YunxiNeural")),
                cosyvoice_voice=str(data.get("cosyvoice_voice", "longxiaochun")),
                system_prompt=str(data.get("system_prompt", "")).strip(),
                templates={str(k): str(v) for k, v in (data.get("templates") or {}).items()},
            )

    @property
    def current(self) -> PersonaProfile:
        return self._profiles[self._current_id]

    def switch(self, persona_id: str) -> PersonaProfile:
        if persona_id not in self._profiles:
            raise ValueError(f"未知人设: {persona_id}，可选: {list(self._profiles)}")
        self._current_id = persona_id
        return self.current

    def available_ids(self) -> list[str]:
        return list(self._profiles.keys())

    def render_template(self, event: GameEvent) -> PersonaOutput:
        """零成本本地模板渲染（用于 P0 秒播及无 LLM Key 时的兜底）。"""
        profile = self.current
        event_key = event.event
        if event_key == "player_death" and int(event.data.get("death_streak", 1)) >= 3:
            event_key = "player_death_streak"

        tpl = profile.templates.get(event_key, "")
        safe_data: dict[str, Any] = dict(event.data)
        if "enemies" in safe_data and isinstance(safe_data["enemies"], list):
            safe_data["enemies"] = "、".join(str(x) for x in safe_data["enemies"])

        try:
            text = tpl.format(**safe_data) if tpl else f"{event.event}: {safe_data}"
        except KeyError:
            text = tpl or f"{event.event}"

        emotion, intensity = self._map_emotion(event)
        cache_key = f"{profile.id}_{event.event}" if event.priority == EventPriority.P0_EMERGENCY else None
        return PersonaOutput(
            text=text,
            emotion=emotion,
            intensity=intensity,
            priority=event.priority,
            source_event=event.event,
            cache_key=cache_key,
            used_llm=False,
        )

    @staticmethod
    def _map_emotion(event: GameEvent) -> tuple[str, float]:
        if event.priority == EventPriority.P0_EMERGENCY:
            return "urgent", 0.95
        if event.event == "player_kill":
            return "hyped", 0.85
        if event.event == "player_death":
            return "comfort", 0.65
        if event.priority == EventPriority.P1_OBJECTIVE:
            return "calm", 0.75
        return "calm", 0.5
