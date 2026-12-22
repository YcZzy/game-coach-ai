"""对局生命周期状态机。"""

from __future__ import annotations

from collections.abc import Callable

from core.events import GamePhase

PhaseCallback = Callable[[GamePhase, GamePhase], None]


class GameStateMachine:
    """管理 IDLE_DESKTOP -> PRE_GAME -> IN_GAME -> POST_GAME 状态流转。"""

    _ALLOWED_TRANSITIONS: dict[GamePhase, set[GamePhase]] = {
        GamePhase.IDLE_DESKTOP: {GamePhase.PRE_GAME, GamePhase.IN_GAME},
        GamePhase.PRE_GAME: {GamePhase.IN_GAME, GamePhase.IDLE_DESKTOP},
        GamePhase.IN_GAME: {GamePhase.POST_GAME, GamePhase.IDLE_DESKTOP},
        GamePhase.POST_GAME: {GamePhase.IDLE_DESKTOP, GamePhase.PRE_GAME},
    }

    def __init__(self, initial: GamePhase = GamePhase.IDLE_DESKTOP) -> None:
        self._phase = initial
        self._listeners: list[PhaseCallback] = []

    @property
    def phase(self) -> GamePhase:
        return self._phase

    def on_change(self, callback: PhaseCallback) -> None:
        self._listeners.append(callback)

    def transition_to(self, target: GamePhase) -> bool:
        if target == self._phase:
            return False
        if target not in self._ALLOWED_TRANSITIONS.get(self._phase, set()):
            return False
        old = self._phase
        self._phase = target
        for cb in list(self._listeners):
            cb(old, target)
        return True

    def is_in_game(self) -> bool:
        return self._phase == GamePhase.IN_GAME
