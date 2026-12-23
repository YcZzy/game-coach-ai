"""内置轻量桌面宠物（无外部依赖，对标鹅次元桌面陪伴交互）。

特性：
- 角色主题随人设区分（开黑老哥 / 冷静教练 / 元气陪玩），会眨眼、呼吸、说话口型同步；
- 对局中真正启用 Windows 鼠标穿透（`WS_EX_TRANSPARENT | WS_EX_LAYERED`），不抢游戏点击；
- 鹅次元风格互动：
  - 单击互动（戳一戳气泡反应）；
  - 双击 / 右键快捷菜单（切换伙伴、静音/播报密度、快捷记时、查性能、看高光、折叠/展开）；
  - 内嵌快捷输入条（无需切回终端就能打字问陪玩）；
  - 顶部紧凑状态胶囊（界面状态、静音/精简、麦克风聆听、动态计时倒计时）；
  - 高光时刻金色卡片（多杀 / 连杀 / 极限逃生 / 逆风反杀）；
- 性能优先：
  - 静止空闲时动画降频至 300ms、队列轮询 100ms，且不重复重绘未变动的画布元素；
  - 启动优先检测 `sys.executable`，避免反复拉起多个 Python 子进程探测 tkinter。

单独预览：
    python ui_bridge/local_pet.py --demo
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

BG_COLOR = "#010203"  # 作为透明色键的背景色（画面中不使用这个颜色）

EMOTION_ACCENT = {
    "urgent": "#e5484d",
    "alert": "#e5484d",
    "hyped": "#f59e0b",
    "cheer": "#f59e0b",
    "comfort": "#ec4899",
    "playful": "#8b5cf6",
    "calm": "#3b82f6",
    "neutral": "#3b82f6",
    "highlight": "#d97706",
}

PERSONA_NAMES = {"bro": "开黑老哥", "coach": "冷静教练", "companion": "元气陪玩"}

PERSONA_THEMES = {
    "bro": {
        "body": "#e8f3ff",
        "outline": "#2f5d8a",
        "headset": "#243b55",
        "ear": "#ffb84d",
        "badge": "#2f5d8a",
        "blush": "#ffd6dc",
        "poke": "干嘛戳我！快盯小地图！",
    },
    "coach": {
        "body": "#e2e8f0",
        "outline": "#0f766e",
        "headset": "#1e293b",
        "ear": "#14b8a6",
        "badge": "#0f766e",
        "blush": "#cbd5e1",
        "poke": "收到，保持专注，随时报点。",
    },
    "companion": {
        "body": "#fff1f5",
        "outline": "#db2777",
        "headset": "#831843",
        "ear": "#f472b6",
        "badge": "#db2777",
        "blush": "#fda4af",
        "poke": "嘻嘻，我在一直陪着你呢~",
    },
}

VERBOSITY_LABELS = {"full": "全", "concise": "简", "danger_only": "危"}


class LocalPetProcess:
    """在主进程中启动/驱动内置桌宠子进程，并接收桌宠双向交互事件。"""

    def __init__(self, script_path: str | Path | None = None, enabled: bool = True) -> None:
        self.script_path = Path(script_path) if script_path else Path(__file__).resolve()
        self.enabled = enabled
        self._proc: subprocess.Popen[str] | None = None
        self._python: str | None = None
        self._lock = threading.Lock()
        self._persona_id = "bro"
        self._persona_name = "开黑老哥"
        self._events: "queue.Queue[dict[str, Any]]" = queue.Queue(maxsize=32)
        self._reader: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _candidate_pythons(self) -> list[str]:
        candidates: list[str] = []
        # 优先当前 Python 解释器（最快，多数环境直接命中，避免额外探测进程）
        if sys.executable:
            candidates.append(sys.executable)
        local = os.environ.get("LOCALAPPDATA", "")
        if local:
            py_root = Path(local) / "Programs" / "Python"
            if py_root.exists():
                for d in sorted(py_root.glob("Python3*"), reverse=True):
                    exe = d / "python.exe"
                    if exe.exists():
                        candidates.append(str(exe))
        for name in ("python", "python3"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
        seen: set[str] = set()
        out: list[str] = []
        for c in candidates:
            key = os.path.normcase(os.path.abspath(c))
            if key not in seen:
                seen.add(key)
                out.append(c)
        return out

    def _find_tk_python(self) -> str | None:
        if self._python and Path(self._python).exists():
            return self._python
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        for cand in self._candidate_pythons():
            try:
                res = subprocess.run(
                    [cand, "-c", "import tkinter"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    creationflags=creation,
                )
            except Exception:
                continue
            if res.returncode == 0:
                self._python = cand
                return cand
        return None

    def _stdout_reader(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if isinstance(ev, dict):
                    try:
                        self._events.put_nowait(ev)
                    except queue.Full:
                        try:
                            self._events.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self._events.put_nowait(ev)
                        except queue.Full:
                            pass
        except Exception:
            pass

    def poll_events(self) -> list[dict[str, Any]]:
        """非阻塞获取桌宠回传的交互事件（如聊天输入/切换人设/静音/快捷记时）。"""
        out: list[dict[str, Any]] = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                break
        return out

    def start(self) -> bool:
        if not self.enabled:
            return False
        if self.alive:
            return True
        python = self._find_tk_python()
        if not python:
            print("[PET:WARN] 未找到带 tkinter 的 Python，内置桌宠不可用（不影响语音与播报）。")
            return False
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        try:
            self._proc = subprocess.Popen(
                [python, str(self.script_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=creation,
                env=env,
            )
        except Exception as exc:
            print(f"[PET:WARN] 内置桌宠启动失败: {exc}")
            self._proc = None
            return False
        self._reader = threading.Thread(
            target=self._stdout_reader, args=(self._proc,), name="pet-stdout-reader", daemon=True
        )
        self._reader.start()
        self.handle("persona_change", {"id": self._persona_id, "name": self._persona_name, "voice": ""})
        return True

    def handle(self, msg_type: str, payload: dict) -> None:
        """接收桥接消息并转成 stdin JSON 行发给桌宠子进程。"""
        if not self.alive or self._proc is None or self._proc.stdin is None:
            return
        if msg_type == "persona_change":
            if payload.get("id"):
                self._persona_id = str(payload["id"])
            if payload.get("name"):
                self._persona_name = str(payload["name"])
        line = json.dumps({"type": msg_type, "payload": payload}, ensure_ascii=False) + "\n"
        with self._lock:
            try:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            except Exception:
                pass

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=0.8)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 子进程侧：tkinter 界面
# ---------------------------------------------------------------------------


def _emit_to_parent(payload: dict[str, Any]) -> None:
    try:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _round_rect(canvas: Any, x1: float, y1: float, x2: float, y2: float, r: float, **kwargs: Any) -> Any:
    points = [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


def _set_windows_click_through(root: Any, enabled: bool) -> None:
    """在 Windows 上启用/关闭真正的鼠标穿透（WS_EX_TRANSPARENT | WS_EX_LAYERED）。"""
    if os.name != "nt":
        return
    try:
        import ctypes

        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if enabled:
            new_style = style | WS_EX_LAYERED | WS_EX_TRANSPARENT
        else:
            new_style = style & ~WS_EX_TRANSPARENT
        if new_style != style:
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
    except Exception:
        pass


class PetWindow:
    def __init__(self, demo: bool = False) -> None:
        import random
        import tkinter as tk
        import tkinter.font as tkfont

        if os.name == "nt":
            try:
                import ctypes

                user32 = ctypes.windll.user32
                if not (hasattr(user32, "SetProcessDpiAwarenessContext") and user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))):
                    user32.SetProcessDPIAware()
            except Exception:
                pass

        self.tk = tk
        self.random = random
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=BG_COLOR)
        try:
            self.root.attributes("-transparentcolor", BG_COLOR)
        except Exception:
            pass
        self.root.title("Game Coach Pet")

        self.w, self.h = 390, 290
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x = max(0, sw - self.w - 24)
        y = max(0, sh - self.h - 72)
        self.x, self.y = x, y
        self.root.geometry(f"{self.w}x{self.h}+{x}+{y}")

        self.canvas = tk.Canvas(
            self.root, width=self.w, height=self.h, bg=BG_COLOR, highlightthickness=0, bd=0
        )
        self.canvas.pack()

        self.msg_queue: "queue.Queue[dict]" = queue.Queue()
        self.bubble_items: list[int] = []
        self.bubble_until = 0.0
        self.speech_until = 0.0
        self.accent = EMOTION_ACCENT["calm"]
        self.blink_until = 0.0
        self.next_blink = time.time() + 3.0
        self.eyes_hidden = False
        self.mouth_open = False
        self.talk_phase = False
        self.bob = 0
        self.alpha = 1.0
        self.persona_id = "bro"
        self.name_text = PERSONA_NAMES["bro"]
        self.drag_off = (0, 0)
        self.drag_moved = False
        self.collapsed = False
        self.click_through = False
        self.mic_state = "idle"
        self.status_text = "待机"
        self.timer_text = ""
        self.input_win: Any = None
        self.input_entry: Any = None
        self.skin_dir = Path(__file__).resolve().parent / "skins"
        self._skin_image: Any = None
        self._skin_item: int | None = None
        self._vector_items: list[int] = []

        try:
            self.font_bubble = tkfont.Font(family="Microsoft YaHei UI", size=11)
            self.font_name = tkfont.Font(family="Microsoft YaHei UI", size=9, weight="bold")
            self.font_status = tkfont.Font(family="Microsoft YaHei UI", size=8)
        except Exception:
            self.font_bubble = ("Microsoft YaHei UI", 11)
            self.font_name = ("Microsoft YaHei UI", 9, "bold")
            self.font_status = ("Microsoft YaHei UI", 8)

        self._build_character()
        self._build_menu()
        self._bind()
        self._poll_queue()
        self._animate()
        if demo:
            self.root.after(300, lambda: self.set_status("对局", muted=False, verbosity="full", timer="炎魔 45s"))
            self.root.after(500, lambda: self.show_speech("兄弟快退！旁边冒出来 对面张莺莺 了，别贪！", "urgent", 0))
            self.root.after(3800, lambda: self.apply_persona("companion", "元气陪玩"))
            self.root.after(4100, lambda: self.show_speech("哇啊啊 2 杀！！刚刚那波简直帅炸啦！", "highlight", 3, title="高光时刻"))

    # ---------- 角色绘制 ----------
    def _build_character(self) -> None:
        c = self.canvas
        theme = PERSONA_THEMES.get(self.persona_id, PERSONA_THEMES["bro"])
        cx, cy = 78, 162
        self.cx, self.cy = cx, cy
        t = ("char",)
        # 顶部紧凑状态胶囊（界面 / 播报模式 / 麦克风 / 动态计时）
        self.status_bg = _round_rect(c, cx - 58, cy - 58, cx + 58, cy - 36, 9, fill="#1e293b", outline=theme["outline"], width=1, tags=t)
        self.mic_dot = c.create_oval(cx - 50, cy - 51, cx - 42, cy - 43, fill="#64748b", outline="", tags=t)
        self.status_item = c.create_text(cx + 4, cy - 47, text=self.status_text, fill="#f8fafc", font=self.font_status, tags=t)

        # 身体（矢量默认立绘，若存在 ui_bridge/skins/<persona_id>.png 则优先显示自定义立绘皮肤）
        self.body_item = c.create_oval(cx - 46, cy - 24, cx + 46, cy + 64, fill=theme["body"], outline=theme["outline"], width=3, tags=t)
        belly = c.create_oval(cx - 30, cy + 16, cx + 30, cy + 56, fill="#ffffff", outline="", tags=t)
        # 耳机
        self.headband_item = c.create_arc(cx - 52, cy - 28, cx + 52, cy + 36, start=20, extent=140, style="arc", outline=theme["headset"], width=6, tags=t)
        self.ear_l = c.create_oval(cx - 56, cy + 2, cx - 38, cy + 32, fill=theme["ear"], outline=theme["headset"], width=3, tags=t)
        self.ear_r = c.create_oval(cx + 38, cy + 2, cx + 56, cy + 32, fill=theme["ear"], outline=theme["headset"], width=3, tags=t)
        # 麦克风杆
        mic_line = c.create_line(cx - 2, cy + 30, cx - 26, cy + 46, fill=theme["headset"], width=3, tags=t)
        mic_tip = c.create_oval(cx - 32, cy + 42, cx - 22, cy + 52, fill=theme["headset"], outline="", tags=t)
        # 眼睛
        self.eye_l = c.create_oval(cx - 24, cy - 8, cx - 10, cy + 10, fill="#1f2d3d", outline="", tags=t)
        self.eye_r = c.create_oval(cx + 10, cy - 8, cx + 24, cy + 10, fill="#1f2d3d", outline="", tags=t)
        glint_l = c.create_oval(cx - 20, cy - 5, cx - 16, cy, fill="#ffffff", outline="", tags=t)
        glint_r = c.create_oval(cx + 14, cy - 5, cx + 18, cy, fill="#ffffff", outline="", tags=t)
        # 腮红
        self.blush_l = c.create_oval(cx - 36, cy + 8, cx - 24, cy + 18, fill=theme["blush"], outline="", tags=t)
        self.blush_r = c.create_oval(cx + 24, cy + 8, cx + 36, cy + 18, fill=theme["blush"], outline="", tags=t)
        # 嘴巴
        self.mouth = c.create_arc(cx - 12, cy + 12, cx + 12, cy + 32, start=200, extent=140, style="arc", outline="#1f2d3d", width=3, tags=t)
        self._vector_items = [
            self.body_item, belly, self.headband_item, self.ear_l, self.ear_r,
            mic_line, mic_tip, self.eye_l, self.eye_r, glint_l, glint_r,
            self.blush_l, self.blush_r, self.mouth,
        ]
        # 名牌
        self.tag_bg = _round_rect(c, cx - 44, cy + 70, cx + 44, cy + 94, 8, fill=theme["badge"], outline="", tags=t)
        self.name_item = c.create_text(cx, cy + 82, text=self.name_text, fill="#ffffff", font=self.font_name, tags=t)
        self._apply_skin_if_available(self.persona_id)

    def _apply_skin_if_available(self, persona_id: str) -> bool:
        """若存在 ui_bridge/skins/<persona_id>.png|.gif，用标准库 PhotoImage 加载自定义立绘。"""
        c = self.canvas
        if self._skin_item is not None:
            try:
                c.delete(self._skin_item)
            except Exception:
                pass
            self._skin_item = None
        self._skin_image = None
        for ext in (".png", ".gif"):
            skin_path = self.skin_dir / f"{persona_id}{ext}"
            if skin_path.exists():
                try:
                    img = self.tk.PhotoImage(file=str(skin_path))
                    # 过大立绘自动整数倍缩小，避免撑出桌宠窗口
                    w, h = img.width(), img.height()
                    factor = max(1, (max(w, h) + 109) // 110)
                    if factor > 1:
                        img = img.subsample(factor, factor)
                    self._skin_image = img
                    self._skin_item = c.create_image(self.cx, self.cy + 18, image=img, tags=("char",))
                    for item in self._vector_items:
                        c.itemconfigure(item, state="hidden")
                    return True
                except Exception:
                    break
        for item in self._vector_items:
            try:
                c.itemconfigure(item, state="normal")
            except Exception:
                pass
        return False

    def apply_persona(self, persona_id: str, name: str = "") -> None:
        pid = persona_id if persona_id in PERSONA_THEMES else self.persona_id
        self.persona_id = pid
        theme = PERSONA_THEMES[pid]
        disp = name or PERSONA_NAMES.get(pid, self.name_text)
        self.name_text = disp
        c = self.canvas
        try:
            c.itemconfigure(self.body_item, fill=theme["body"], outline=theme["outline"])
            c.itemconfigure(self.headband_item, outline=theme["headset"])
            c.itemconfigure(self.ear_l, fill=theme["ear"], outline=theme["headset"])
            c.itemconfigure(self.ear_r, fill=theme["ear"], outline=theme["headset"])
            c.itemconfigure(self.blush_l, fill=theme["blush"])
            c.itemconfigure(self.blush_r, fill=theme["blush"])
            c.itemconfigure(self.tag_bg, fill=theme["badge"])
            c.itemconfigure(self.status_bg, outline=theme["outline"])
            c.itemconfigure(self.name_item, text=disp)
            self._apply_skin_if_available(pid)
        except Exception:
            pass

    def _build_menu(self) -> None:
        tk = self.tk
        m = tk.Menu(self.root, tearoff=0)
        m.add_command(label="发一句话提问...", command=self._open_chat_box)
        m.add_separator()
        pm = tk.Menu(m, tearoff=0)
        pm.add_command(label="开黑老哥 (bro)", command=lambda: _emit_to_parent({"type": "command", "text": "切换老哥"}))
        pm.add_command(label="冷静教练 (coach)", command=lambda: _emit_to_parent({"type": "command", "text": "切换教练"}))
        pm.add_command(label="元气陪玩 (companion)", command=lambda: _emit_to_parent({"type": "command", "text": "切换陪玩"}))
        m.add_cascade(label="切换伙伴", menu=pm)

        vm = tk.Menu(m, tearoff=0)
        vm.add_command(label="全部播报", command=lambda: _emit_to_parent({"type": "command", "text": "全部播报"}))
        vm.add_command(label="精简播报", command=lambda: _emit_to_parent({"type": "command", "text": "少说点"}))
        vm.add_command(label="只报危险", command=lambda: _emit_to_parent({"type": "command", "text": "只报危险"}))
        vm.add_command(label="静音 1 分钟", command=lambda: _emit_to_parent({"type": "command", "text": "安静一分钟"}))
        vm.add_command(label="恢复播报", command=lambda: _emit_to_parent({"type": "command", "text": "恢复播报"}))
        m.add_cascade(label="播报模式", menu=vm)

        tm = tk.Menu(m, tearoff=0)
        tm.add_command(label="炎魔刚打完", command=lambda: _emit_to_parent({"type": "command", "text": "炎魔刚打完"}))
        tm.add_command(label="熊王刚打完", command=lambda: _emit_to_parent({"type": "command", "text": "熊王刚打完"}))
        tm.add_command(label="神符刚刷", command=lambda: _emit_to_parent({"type": "command", "text": "神符刚刷"}))
        m.add_cascade(label="快捷记时", menu=tm)

        m.add_separator()
        m.add_command(label="查看上局复盘", command=lambda: _emit_to_parent({"type": "command", "text": "查看复盘"}))
        m.add_command(label="查看最近高光", command=lambda: _emit_to_parent({"type": "command", "text": "回顾高光"}))
        m.add_command(label="查看性能/内存", command=lambda: _emit_to_parent({"type": "command", "text": "性能状态"}))
        m.add_command(label="折叠 / 展开", command=self._toggle_collapse)
        m.add_command(label="隐藏桌宠", command=lambda: self.root.destroy())
        self.menu = m

    def _bind(self) -> None:
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Double-Button-1>", lambda _e: self._open_chat_box())
        self.canvas.bind("<Button-3>", self._on_right_click)

    def _on_press(self, event: Any) -> None:
        self.drag_off = (event.x_root - self.x, event.y_root - self.y)
        self.drag_moved = False

    def _on_drag(self, event: Any) -> None:
        nx = event.x_root - self.drag_off[0]
        ny = event.y_root - self.drag_off[1]
        if abs(nx - self.x) > 3 or abs(ny - self.y) > 3:
            self.drag_moved = True
        self.x, self.y = nx, ny
        self.root.geometry(f"{self.w}x{self.h}+{self.x}+{self.y}")

    def _on_release(self, _event: Any) -> None:
        if not self.drag_moved:
            # 单击戳一戳互动
            theme = PERSONA_THEMES.get(self.persona_id, PERSONA_THEMES["bro"])
            self.bob = -6
            if not self.bubble_items:
                self.show_speech(theme["poke"], "playful", 3, title="互动")
            _emit_to_parent({"type": "poke"})

    def _on_right_click(self, event: Any) -> None:
        try:
            self.menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.menu.grab_release()

    def _open_chat_box(self) -> None:
        if self.input_win is not None:
            try:
                self.input_win.lift()
                self.input_entry.focus_set()
                return
            except Exception:
                self.input_win = None
        tk = self.tk
        win = tk.Toplevel(self.root)
        win.title("问问小助手")
        win.attributes("-topmost", True)
        win.geometry(f"320x42+{max(0, self.x + 20)}+{max(0, self.y + self.h - 10)}")
        win.configure(bg="#0f172a")
        entry = tk.Entry(win, font=self.font_bubble, bg="#1e293b", fg="#f8fafc", insertbackground="#f8fafc", bd=0)
        entry.pack(side="left", fill="both", expand=True, padx=8, pady=7)

        def _submit(_e: Any = None) -> None:
            txt = entry.get().strip()
            if txt:
                _emit_to_parent({"type": "chat", "text": txt})
                self.show_speech("收到，我想想…", "calm", 2, title="思考中")
            try:
                win.destroy()
            except Exception:
                pass
            self.input_win = None

        btn = tk.Button(win, text="发送", command=_submit, bg="#3b82f6", fg="#ffffff", bd=0, padx=10)
        btn.pack(side="right", padx=6, pady=6)
        entry.bind("<Return>", _submit)
        entry.bind("<Escape>", lambda _e: win.destroy())
        win.protocol("WM_DELETE_WINDOW", lambda: (setattr(self, "input_win", None), win.destroy()))
        entry.focus_set()
        self.input_win = win
        self.input_entry = entry

    def _toggle_collapse(self) -> None:
        self.set_collapsed(not self.collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self.collapsed = bool(collapsed)
        if self.collapsed:
            self.clear_bubble()
            self.root.geometry(f"156x110+{self.x + 230}+{self.y + 180}")
            self.root.attributes("-alpha", 0.55)
        else:
            self.root.geometry(f"{self.w}x{self.h}+{self.x}+{self.y}")
            self.root.attributes("-alpha", self.alpha)

    def set_status(self, screen: str = "", muted: bool = False, verbosity: str = "full", timer: str = "", ram_mb: float = 0.0) -> None:
        short = screen.split("（", 1)[0].replace("界面", "")[:4] if screen else "待机"
        if muted:
            label = "静音中"
        elif timer:
            label = timer[:10]
        else:
            vtag = VERBOSITY_LABELS.get(verbosity, "全")
            label = f"{short}·{vtag}"
        if ram_mb > 0 and not muted and not timer and len(label) <= 5:
            label = f"{label} {int(round(ram_mb))}M"
        if label != self.status_text:
            self.status_text = label
            try:
                self.canvas.itemconfigure(self.status_item, text=label)
            except Exception:
                pass

    def set_mic_state(self, state: str) -> None:
        self.mic_state = state
        color = {"listening": "#22c55e", "thinking": "#f59e0b"}.get(state, "#64748b")
        try:
            self.canvas.itemconfigure(self.mic_dot, fill=color)
        except Exception:
            pass

    # ---------- 气泡 ----------
    def clear_bubble(self) -> None:
        for item in self.bubble_items:
            self.canvas.delete(item)
        self.bubble_items = []
        self.bubble_until = 0.0
        self.speech_until = 0.0

    def show_speech(self, text: str, emotion: str = "calm", priority: int = 2, title: str = "") -> None:
        text = str(text or "").strip()
        if not text:
            return
        if self.collapsed:
            self.set_collapsed(False)
        self.clear_bubble()
        accent = EMOTION_ACCENT.get(str(emotion).lower(), EMOTION_ACCENT["calm"])
        if priority == 0:
            accent = EMOTION_ACCENT["urgent"]
        self.accent = accent
        c = self.canvas
        x1, y1, x2 = 132, 24, 380
        text_w = 212
        approx_lines = max(1, int(len(text) / 14) + text.count("\n") + 1)
        bubble_h = max(68, min(168, 28 + approx_lines * 25))
        y2 = y1 + bubble_h
        is_hl = str(emotion).lower() == "highlight"
        bg = "#fffbeb" if is_hl else "#ffffff"
        label = title or ("紧急提醒" if priority == 0 else ("高光时刻" if is_hl else "战术提示"))
        items: list[int] = [
            c.create_polygon(x1 + 6, y2 - 46, x1 - 14, y2 - 24, x1 + 10, y2 - 26, fill=bg, outline=accent, width=2),
            _round_rect(c, x1, y1, x2, y2, 16, fill=bg, outline=accent, width=3),
            c.create_line(x1 + 6, y2 - 43, x1 + 10, y2 - 28, fill=bg, width=3),
            c.create_oval(x1 + 14, y1 + 12, x1 + 24, y1 + 22, fill=accent, outline=""),
            c.create_text(x1 + 30, y1 + 17, anchor="w", text=label, fill=accent, font=("Microsoft YaHei UI", 9, "bold")),
            c.create_text(x1 + 16, y1 + 36, anchor="nw", width=text_w, text=text, fill="#1f2937", font=self.font_bubble, justify="left"),
        ]
        self.bubble_items = [i for i in items if i]
        duration = max(2.8, min(9.0, 2.0 + len(text) * 0.17))
        now = time.time()
        self.bubble_until = now + duration
        self.speech_until = now + min(duration, 0.9 + len(text) * 0.14)
        self.bob = -5

    def _poll_queue(self) -> None:
        handled = False
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                self._handle_message(msg)
                handled = True
        except queue.Empty:
            pass
        # 空闲时 100ms 轮询（10Hz），降低 CPU 唤醒次数
        self.root.after(45 if handled else 100, self._poll_queue)

    def _handle_message(self, msg: dict) -> None:
        mtype = str(msg.get("type", ""))
        payload = msg.get("payload") or {}
        if mtype == "speak":
            raw_priority = payload.get("priority", 2)
            try:
                priority = int(raw_priority) if raw_priority is not None else 2
            except (TypeError, ValueError):
                priority = 2
            self.show_speech(
                str(payload.get("text", "")),
                str(payload.get("emotion", "calm")),
                priority,
            )
        elif mtype == "highlight":
            self.show_speech(str(payload.get("text", "")), "highlight", 3, title="高光时刻")
        elif mtype == "interrupt":
            self.clear_bubble()
            self.bob = 5
        elif mtype == "persona_change":
            self.apply_persona(str(payload.get("id", "")), str(payload.get("name", "")))
        elif mtype == "status_update":
            self.set_status(
                screen=str(payload.get("screen", "")),
                muted=bool(payload.get("muted", False)),
                verbosity=str(payload.get("verbosity", "full")),
                timer=str(payload.get("timer", "")),
                ram_mb=float(payload.get("ram_mb", 0.0) or 0.0),
            )
        elif mtype == "mic_state":
            self.set_mic_state(str(payload.get("state", "idle")))
        elif mtype == "pet_visibility":
            self.set_collapsed(bool(payload.get("collapsed", False)))
        elif mtype == "window_mode":
            mode = str(payload.get("mode", "desktop_companion"))
            self.alpha = 0.84 if mode == "in_game_minimal" else 1.0
            self.click_through = bool(payload.get("click_through", False))
            try:
                if not self.collapsed:
                    self.root.attributes("-alpha", self.alpha)
            except Exception:
                pass
            _set_windows_click_through(self.root, self.click_through)

    # ---------- 动画（静止低频节能，说话/眨眼/弹跳才切高频）----------
    def _animate(self) -> None:
        now = time.time()
        c = self.canvas
        active = False

        if self._skin_item is not None:
            # 使用 PNG/GIF 自定义皮肤时跳过矢量眨眼与嘴型重绘
            if self.bob != 0:
                active = True
                step = max(-2, min(2, -self.bob))
                c.move("char", 0, step)
                self.bob += step
            if self.bubble_items and now >= self.bubble_until:
                self.clear_bubble()
            self.root.after(110 if active else 300, self._animate)
            return

        if now >= self.next_blink:
            self.blink_until = now + 0.13
            self.next_blink = now + self.random.uniform(2.5, 5.5)
        want_hidden = now < self.blink_until
        if want_hidden != self.eyes_hidden:
            self.eyes_hidden = want_hidden
            eye_state = "hidden" if want_hidden else "normal"
            c.itemconfigure(self.eye_l, state=eye_state)
            c.itemconfigure(self.eye_r, state=eye_state)
            active = True

        if now < self.speech_until:
            active = True
            self.talk_phase = not self.talk_phase
            self.mouth_open = True
            if self.talk_phase:
                c.coords(self.mouth, self.cx - 8, self.cy + 16, self.cx + 8, self.cy + 30)
                c.itemconfigure(self.mouth, start=0, extent=180)
            else:
                c.coords(self.mouth, self.cx - 12, self.cy + 12, self.cx + 12, self.cy + 30)
                c.itemconfigure(self.mouth, start=200, extent=140)
        elif self.mouth_open:
            # 只在刚刚闭嘴的那一帧重绘一次，空闲期零画布操作
            self.mouth_open = False
            c.coords(self.mouth, self.cx - 12, self.cy + 12, self.cx + 12, self.cy + 32)
            c.itemconfigure(self.mouth, start=200, extent=140)

        if self.bob != 0:
            active = True
            step = max(-2, min(2, -self.bob))
            c.move("char", 0, step)
            self.bob += step

        if self.bubble_items and now >= self.bubble_until:
            self.clear_bubble()

        # 空闲时 300ms 一帧（3.3Hz），活跃动画时 110ms 一帧（9Hz）
        self.root.after(110 if active else 300, self._animate)

    def run(self) -> None:
        self.root.mainloop()


def _stdin_reader(q: "queue.Queue[dict]") -> None:
    try:
        stream = sys.stdin
        if stream is None:
            return
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                q.put(json.loads(line))
            except Exception:
                continue
    except Exception:
        pass
    q.put({"type": "__eof__", "payload": {}})


def main() -> None:
    parser = argparse.ArgumentParser(description="Game Coach 内置桌面宠物")
    parser.add_argument("--demo", action="store_true", help="显示示例播报与人设主题预览")
    args = parser.parse_args()

    pet = PetWindow(demo=args.demo)
    if not args.demo:
        threading.Thread(target=_stdin_reader, args=(pet.msg_queue,), daemon=True).start()
        orig_handler = pet._handle_message

        def _patched(msg: dict) -> None:
            if msg.get("type") == "__eof__":
                try:
                    pet.root.destroy()
                except Exception:
                    pass
                return
            orig_handler(msg)

        pet._handle_message = _patched  # type: ignore[method-assign]
    pet.run()


if __name__ == "__main__":
    main()
