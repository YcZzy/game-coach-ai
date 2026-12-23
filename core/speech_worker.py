"""后台异步播报线程：把 P1–P3 的 LLM 润色与云端 TTS 下载移出实时抓屏主循环。"""

from __future__ import annotations

import queue as stdlib_queue
import threading


class AsyncSpeechWorker:
    """带代数取消（generation）的有界后台播报队列。"""

    def __init__(self, max_pending: int = 4) -> None:
        self._tasks: stdlib_queue.Queue[tuple[int, object] | None] = stdlib_queue.Queue(maxsize=max(1, max_pending))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gen = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="m3guo-speech-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.clear()
        try:
            self._tasks.put_nowait(None)
        except stdlib_queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def clear(self) -> int:
        with self._lock:
            self._gen += 1
            cur_gen = self._gen
        while True:
            try:
                self._tasks.get_nowait()
            except stdlib_queue.Empty:
                break
        return cur_gen

    def submit(self, fn: object) -> None:
        with self._lock:
            gen = self._gen
        item = (gen, fn)
        try:
            self._tasks.put_nowait(item)
        except stdlib_queue.Full:
            # 队列满时丢弃最旧一条，保证新战术信息优先
            try:
                self._tasks.get_nowait()
            except stdlib_queue.Empty:
                pass
            try:
                self._tasks.put_nowait(item)
            except stdlib_queue.Full:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._tasks.get(timeout=0.3)
            except stdlib_queue.Empty:
                continue
            if item is None:
                break
            gen, fn = item
            with self._lock:
                if gen != self._gen:
                    continue
            try:
                if callable(fn):
                    fn()
            except Exception as exc:
                print(f"[SPEECH:WARN] 后台播报任务失败: {exc}")
