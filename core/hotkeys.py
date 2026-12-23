"""Windows 全局热键管理（纯 ctypes 零依赖，非 Windows 环境优雅跳过）。

默认热键：
- Ctrl+Shift+M : 一键静音/恢复
- Ctrl+Shift+H : 一键折叠/展开桌宠/微 HUD
- Ctrl+Shift+R : 一键重播上一句
- Ctrl+Shift+V : 循环切换话量档（social / balanced / focus）
"""

from __future__ import annotations

from collections.abc import Callable
import sys
import threading

MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312

DEFAULT_HOTKEYS: tuple[tuple[int, str, int], ...] = (
    (1, "mute_toggle", ord("M")),
    (2, "hud_toggle", ord("H")),
    (3, "replay", ord("R")),
    (4, "talk_mode_cycle", ord("V")),
)


class GlobalHotkeyManager:
    """后台监听 Windows 全局热键并派发回调；非 Windows 下安全空操作。"""

    def __init__(self, handlers: dict[str, Callable[[], None]] | None = None, enabled: bool = True) -> None:
        self.enabled = bool(enabled) and sys.platform == "win32"
        self.handlers = dict(handlers or {})
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._registered_ids: list[int] = []

    def start(self) -> bool:
        if not self.enabled or not self.handlers:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="global-hotkeys", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _loop(self) -> None:
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            mods = MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT
            id_to_action: dict[int, str] = {}
            for hid, action, vk in DEFAULT_HOTKEYS:
                if action in self.handlers and user32.RegisterHotKey(None, hid, mods, vk):
                    id_to_action[hid] = action
                    self._registered_ids.append(hid)
            if not id_to_action:
                return

            msg = wintypes.MSG()
            while not self._stop.is_set():
                if user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, 1):
                    action = id_to_action.get(int(msg.wParam))
                    cb = self.handlers.get(action or "")
                    if cb is not None:
                        try:
                            cb()
                        except Exception:
                            pass
                else:
                    self._stop.wait(0.08)

            for hid in self._registered_ids:
                try:
                    user32.UnregisterHotKey(None, hid)
                except Exception:
                    pass
            self._registered_ids.clear()
        except Exception:
            return
