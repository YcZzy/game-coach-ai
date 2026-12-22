"""以管理员权限运行实时教练并把日志写入 data/live_run.log。

游戏 MSango.bin 以管理员权限运行，非管理员进程在游戏处于前台时读不到按键状态
（Windows UIPI 隔离），F8 按住说话会失效。通过本入口以管理员身份启动即可正常监听 F8。
"""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys


def main() -> None:
    base = Path(__file__).resolve().parent
    os.chdir(base)
    (base / "data").mkdir(exist_ok=True)
    log_path = base / "data" / "live_run.log"
    log = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = log  # type: ignore[assignment]
    sys.stderr = log  # type: ignore[assignment]
    sys.argv = ["main.py", "--mode", "live"]
    runpy.run_path(str(base / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
