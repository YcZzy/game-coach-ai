"""人设管理器：加载 bro / coach / companion 三套人设并提供模板渲染与情感映射。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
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
    template_variants: dict[str, list[str]]
    qa_prefixes: list[str]
    qa_fallbacks: list[str]


class PersonaManager:
    """管理人设加载、切换及确定性多变体模板兜底渲染。"""

    def __init__(self, personas_dir: Path | None = None, default_persona: str = "bro") -> None:
        self._dir = personas_dir or PERSONAS_DIR
        self._lock = threading.RLock()
        self._profiles: dict[str, PersonaProfile] = {}
        self._variant_cursors: dict[tuple[str, str], int] = {}
        self._load_all()
        self._current_id = default_persona if default_persona in self._profiles else next(iter(self._profiles))

    def _load_all(self) -> None:
        for path in sorted(self._dir.glob("*.yaml")):
            data = load_yaml_file(path)
            pid = str(data.get("id", path.stem))
            templates: dict[str, str] = {}
            variants: dict[str, list[str]] = {}
            for k, v in (data.get("templates") or {}).items():
                key = str(k)
                if isinstance(v, list):
                    cleaned = [str(item).strip() for item in v if str(item).strip()]
                    if cleaned:
                        variants[key] = cleaned
                        templates[key] = cleaned[0]
                else:
                    s = str(v).strip()
                    if s:
                        variants[key] = [s]
                        templates[key] = s
            qa_prefixes = [str(x) for x in (data.get("qa_prefixes") or []) if str(x).strip()]
            qa_fallbacks = [str(x).strip() for x in (data.get("qa_fallbacks") or []) if str(x).strip()]
            self._profiles[pid] = PersonaProfile(
                id=pid,
                name=str(data.get("name", pid)),
                voice=str(data.get("voice", "Dylan")),
                system_prompt=str(data.get("system_prompt", "")).strip(),
                templates=templates,
                template_variants=variants,
                qa_prefixes=qa_prefixes,
                qa_fallbacks=qa_fallbacks,
            )

    def _next_variant(self, profile: PersonaProfile, event_key: str) -> str:
        pool = profile.template_variants.get(event_key) or []
        if not pool:
            return profile.templates.get(event_key, "")
        cursor_key = (profile.id, event_key)
        with self._lock:
            idx = self._variant_cursors.get(cursor_key, 0)
            self._variant_cursors[cursor_key] = idx + 1
        return pool[idx % len(pool)]

    def next_qa_prefix(self) -> str:
        with self._lock:
            profile = self._profiles[self._current_id]
            pool = profile.qa_prefixes
            if not pool:
                return ""
            cursor_key = (profile.id, "__qa_prefix__")
            idx = self._variant_cursors.get(cursor_key, 0)
            self._variant_cursors[cursor_key] = idx + 1
        return pool[idx % len(pool)]

    def next_qa_fallback(self) -> str:
        with self._lock:
            profile = self._profiles[self._current_id]
            pool = profile.qa_fallbacks
            if not pool:
                return "先稳住发育，注意小地图。"
            cursor_key = (profile.id, "__qa_fallback__")
            idx = self._variant_cursors.get(cursor_key, 0)
            self._variant_cursors[cursor_key] = idx + 1
        return pool[idx % len(pool)]

    @property
    def current(self) -> PersonaProfile:
        with self._lock:
            return self._profiles[self._current_id]

    def switch(self, persona_id: str) -> PersonaProfile:
        with self._lock:
            if persona_id not in self._profiles:
                raise ValueError(f"未知人设: {persona_id}，可选: {list(self._profiles)}")
            self._current_id = persona_id
            return self._profiles[persona_id]

    def available_ids(self) -> list[str]:
        return list(self._profiles.keys())

    def render_template(self, event: GameEvent) -> PersonaOutput:
        """零成本本地模板渲染（用于 P0 秒播及无 LLM Key 时的兜底）。"""
        profile = self.current
        event_key = event.event
        if event_key == "player_death" and int(event.data.get("death_streak", 1)) >= 3:
            event_key = "player_death_streak"

        tpl = self._next_variant(profile, event_key)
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
        if event.event in {"player_kill", "multi_kill_hype", "killing_spree", "comeback_moment"}:
            return "hyped", 0.92 if event.event != "player_kill" else 0.85
        if event.event == "low_hp_escape":
            return "playful", 0.8
        if event.event == "player_death":
            return "comfort", 0.65
        if event.priority == EventPriority.P1_OBJECTIVE:
            return "calm", 0.75
        return "calm", 0.5
