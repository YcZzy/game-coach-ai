"""内置轻量桌面宠物（无外部依赖）。

项目原先只提供 Open-LLM-VTuber 的 WebSocket 桥接，本机没装外部桌宠时看不到任何角色。
本模块用系统 Python 自带的 tkinter 启动一个独立的置顶透明小窗：
- 角色：Q 版「小梦」教练，会眨眼、呼吸浮动、说话时张嘴；
- 气泡：实时显示每一句战术播报 / 语音问答回复，按情绪和优先级变色，自动消失；
- 消息来源：主进程通过 stdin 每行一条 JSON 发送桥接消息（speak / interrupt / persona_change / window_mode）；
- 可鼠标左键拖动，放在屏幕右下角，不阻塞主进程；主进程退出后 stdin 断开，窗口自动关闭。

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

BG_COLOR = "#010203"  # 作为透明色键的背景色（画面中不使用这个颜色）

EMOTION_ACCENT = {
    "urgent": "#e5484d",
    "alert": "#e5484d",
    "hyped": "#f59e0b",
    "cheer": "#f59e0b",
    "comfort": "#ec4899",
    "calm": "#3b82f6",
    "neutral": "#3b82f6",
}

PERSONA_NAMES = {"bro": "开黑老哥", "coach": "铁血教练", "companion": "贴心陪玩"}


class LocalPetProcess:
    """在主进程中启动/驱动内置桌宠子进程。"""

    def __init__(self, script_path: str | Path | None = None, enabled: bool = True) -> None:
        self.script_path = Path(script_path) if script_path else Path(__file__).resolve()
        self.enabled = enabled
        self._proc: subprocess.Popen[str] | None = None
        self._python: str | None = None
        self._lock = threading.Lock()
        self._persona_name = "开黑老哥"

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _candidate_pythons(self) -> list[str]:
        candidates: list[str] = []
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
        if sys.executable:
            candidates.append(sys.executable)
        # 去重并保持顺序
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
                    timeout=6,
                    creationflags=creation,
                )
            except Exception:
                continue
            if res.returncode == 0:
                self._python = cand
                return cand
        return None

    def start(self) -> bool:
        if not self.enabled:
            return False
        if self.alive:
            return True
        python = self._find_tk_python()
        if not python:
            print("[PET:WARN] 未找到带 tkinter 的 Python，内置桌宠不可用（不影响语音与播报）。")
            return False
        creation = 0
        if os.name == "nt":
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        try:
            self._proc = subprocess.Popen(
                [python, str(self.script_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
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
        # 启动后立即同步一次初始人设
        self.handle("persona_change", {"id": "", "name": self._persona_name, "voice": ""})
        return True

    def handle(self, msg_type: str, payload: dict) -> None:
        """接收桥接消息并转成 stdin JSON 行发给桌宠子进程。"""
        if not self.alive or self._proc is None or self._proc.stdin is None:
            return
        if msg_type == "persona_change" and payload.get("name"):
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


def _round_rect(canvas, x1, y1, x2, y2, r, **kwargs):
    """画圆角矩形，返回 polygon id。"""
    points = [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


class PetWindow:
    def __init__(self, demo: bool = False) -> None:
        import random
        import tkinter as tk
        import tkinter.font as tkfont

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

        self.w, self.h = 380, 270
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
        self.talk_phase = False
        self.bob = 0
        self.bob_dir = 1
        self.alpha = 1.0
        self.name_text = "开黑老哥"
        self.drag_off = (0, 0)

        try:
            self.font_bubble = tkfont.Font(family="Microsoft YaHei UI", size=11)
            self.font_name = tkfont.Font(family="Microsoft YaHei UI", size=9, weight="bold")
        except Exception:
            self.font_bubble = ("Microsoft YaHei UI", 11)
            self.font_name = ("Microsoft YaHei UI", 9, "bold")

        self._build_character()
        self._bind()
        self._poll_queue()
        self._animate()
        if demo:
            self.root.after(400, lambda: self.show_speech("兄弟快退！旁边冒出来 对面张莺莺 了，别贪！", "urgent", 0))

    # ---------- 角色绘制 ----------
    def _build_character(self) -> None:
        c = self.canvas
        cx, cy = 78, 150
        self.cx, self.cy = cx, cy
        t = ("char",)
        # 身体（圆滚滚的小团子）
        c.create_oval(cx - 46, cy - 24, cx + 46, cy + 64, fill="#e8f3ff", outline="#2f5d8a", width=3, tags=t + ("body",))
        c.create_oval(cx - 30, cy + 16, cx + 30, cy + 56, fill="#ffffff", outline="", tags=t)
        # 耳机头梁
        c.create_arc(cx - 52, cy - 28, cx + 52, cy + 36, start=20, extent=140, style="arc", outline="#243b55", width=6, tags=t)
        # 耳罩
        c.create_oval(cx - 56, cy + 2, cx - 38, cy + 32, fill="#ffb84d", outline="#243b55", width=3, tags=t)
        c.create_oval(cx + 38, cy + 2, cx + 56, cy + 32, fill="#ffb84d", outline="#243b55", width=3, tags=t)
        # 麦克风小杆
        c.create_line(cx - 2, cy + 30, cx - 26, cy + 46, fill="#243b55", width=3, tags=t)
        c.create_oval(cx - 32, cy + 42, cx - 22, cy + 52, fill="#243b55", outline="", tags=t)
        # 眼睛
        self.eye_l = c.create_oval(cx - 24, cy - 8, cx - 10, cy + 10, fill="#1f2d3d", outline="", tags=t)
        self.eye_r = c.create_oval(cx + 10, cy - 8, cx + 24, cy + 10, fill="#1f2d3d", outline="", tags=t)
        c.create_oval(cx - 20, cy - 5, cx - 16, cy, fill="#ffffff", outline="", tags=t)
        c.create_oval(cx + 14, cy - 5, cx + 18, cy, fill="#ffffff", outline="", tags=t)
        # 腮红
        c.create_oval(cx - 36, cy + 8, cx - 24, cy + 18, fill="#ffd6dc", outline="", tags=t)
        c.create_oval(cx + 24, cy + 8, cx + 36, cy + 18, fill="#ffd6dc", outline="", tags=t)
        # 嘴巴
        self.mouth = c.create_arc(cx - 12, cy + 12, cx + 12, cy + 32, start=200, extent=140, style="arc", outline="#1f2d3d", width=3, tags=t)
        # 名牌
        self.tag_bg = c.create_rectangle(cx - 42, cy + 70, cx + 42, cy + 92, fill="#2f5d8a", outline="", tags=t)
        self.name_item = c.create_text(cx, cy + 81, text=self.name_text, fill="#ffffff", font=self.font_name, tags=t)

    def _bind(self) -> None:
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)

    def _on_press(self, event) -> None:
        self.drag_off = (event.x_root - self.x, event.y_root - self.y)

    def _on_drag(self, event) -> None:
        self.x = event.x_root - self.drag_off[0]
        self.y = event.y_root - self.drag_off[1]
        self.root.geometry(f"{self.w}x{self.h}+{self.x}+{self.y}")

    # ---------- 气泡 ----------
    def clear_bubble(self) -> None:
        for item in self.bubble_items:
            self.canvas.delete(item)
        self.bubble_items = []
        self.bubble_until = 0.0
        self.speech_until = 0.0

    def show_speech(self, text: str, emotion: str = "calm", priority: int = 2) -> None:
        text = str(text or "").strip()
        if not text:
            return
        self.clear_bubble()
        accent = EMOTION_ACCENT.get(str(emotion).lower(), EMOTION_ACCENT["calm"])
        if priority == 0:
            accent = EMOTION_ACCENT["urgent"]
        self.accent = accent
        c = self.canvas
        x1, y1, x2 = 128, 24, 368
        # 根据文字长度估算气泡高度
        text_w = 200
        approx_lines = max(1, int(len(text) / 13) + text.count("\n") + 1)
        bubble_h = max(64, min(160, 26 + approx_lines * 26))
        y2 = y1 + bubble_h
        items: list[int] = []
        # 小尾巴
        items.append(c.create_polygon(x1 + 6, y2 - 46, x1 - 14, y2 - 24, x1 + 10, y2 - 26, fill="#ffffff", outline=accent, width=2))
        items.append(_round_rect(c, x1, y1, x2, y2, 16, fill="#ffffff", outline=accent, width=3))
        # 盖住尾巴与气泡的接缝
        items.append(c.create_line(x1 + 6, y2 - 43, x1 + 10, y2 - 28, fill="#ffffff", width=3))
        # 优先级小圆点
        items.append(c.create_oval(x1 + 14, y1 + 12, x1 + 24, y1 + 22, fill=accent, outline=""))
        items.append(
            c.create_text(
                x1 + 30, y1 + 17, anchor="w", text="紧急提醒" if priority == 0 else "战术提示",
                fill=accent, font=("Microsoft YaHei UI", 9, "bold"),
            )
        )
        items.append(
            c.create_text(
                x1 + 16, y1 + 36, anchor="nw", width=text_w, text=text,
                fill="#1f2937", font=self.font_bubble, justify="left",
            )
        )
        self.bubble_items = [i for i in items if i]
        duration = max(2.6, min(9.0, 1.8 + len(text) * 0.17))
        now = time.time()
        self.bubble_until = now + duration
        self.speech_until = now + min(duration, 0.8 + len(text) * 0.14)
        # 气泡弹出时角色嗨一下
        self.bob = -4

    def _poll_queue(self) -> None:
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                self._handle_message(msg)
        except queue.Empty:
            pass
        self.root.after(40, self._poll_queue)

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
        elif mtype == "interrupt":
            self.clear_bubble()
            self.bob = 5
        elif mtype == "persona_change":
            name = str(payload.get("name") or PERSONA_NAMES.get(str(payload.get("id", "")), "") or self.name_text)
            self.name_text = name
            try:
                self.canvas.itemconfigure(self.name_item, text=name)
                width = max(84, min(150, len(name) * 16 + 28))
                self.canvas.coords(
                    self.tag_bg,
                    self.cx - width / 2, self.cy + 70, self.cx + width / 2, self.cy + 92,
                )
            except Exception:
                pass
        elif mtype == "window_mode":
            mode = str(payload.get("mode", "desktop_companion"))
            self.alpha = 0.86 if mode == "in_game_minimal" else 1.0
            try:
                self.root.attributes("-alpha", self.alpha)
            except Exception:
                pass

    # ---------- 动画 ----------
    def _animate(self) -> None:
        now = time.time()
        c = self.canvas
        # 眨眼
        if now >= self.next_blink:
            self.blink_until = now + 0.13
            self.next_blink = now + self.random.uniform(2.2, 5.0)
        eye_state = "hidden" if now < self.blink_until else "normal"
        for eye in (self.eye_l, self.eye_r):
            c.itemconfigure(eye, state=eye_state)
        # 说话时嘴巴张合
        if now < self.speech_until:
            self.talk_phase = not self.talk_phase
            c.itemconfigure(self.mouth, state="normal")
            if self.talk_phase:
                c.coords(self.mouth, self.cx - 8, self.cy + 16, self.cx + 8, self.cy + 30)
                c.itemconfigure(self.mouth, start=0, extent=180)
            else:
                c.coords(self.mouth, self.cx - 12, self.cy + 12, self.cx + 12, self.cy + 30)
                c.itemconfigure(self.mouth, start=200, extent=140)
        else:
            c.coords(self.mouth, self.cx - 12, self.cy + 12, self.cx + 12, self.cy + 32)
            c.itemconfigure(self.mouth, start=200, extent=140)
        # 呼吸浮动
        target = 0
        if self.bob != target:
            step = max(-2, min(2, target - self.bob))
            c.move("char", 0, step)
            self.bob += step
        # 气泡到期自动消失
        if self.bubble_items and now >= self.bubble_until:
            self.clear_bubble()
        self.root.after(110, self._animate)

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
    parser.add_argument("--demo", action="store_true", help="显示一条示例播报用于预览")
    args = parser.parse_args()

    pet = PetWindow(demo=args.demo)
    if not args.demo:
        import tkinter as tk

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
        # 防止 _stdin_reader 的 eof 消息未被队列消费就退出：用 after 让 tkinter 自己检查标志
        def _check_alive() -> None:
            if pet.msg_queue.empty():
                pet.root.after(150, _check_alive)

        del _check_alive
    pet.run()


if __name__ == "__main__":
    main()
