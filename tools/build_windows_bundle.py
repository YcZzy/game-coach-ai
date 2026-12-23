"""生成 Windows 免配置绿色打包配置文件 (PyInstaller spec)。

用法：
    python3 tools/build_windows_bundle.py
    # 生成 dist/game_coach.spec 后在 Windows 执行：
    pyinstaller dist/game_coach.spec
"""

from __future__ import annotations

from pathlib import Path

SPEC_TEMPLATE = """# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

ROOT = Path(SPECPATH).parent

datas = [
    (str(ROOT / "config.example.yaml"), "."),
    (str(ROOT / "adapters" / "m3guo" / "boss_schedule.json"), "adapters/m3guo"),
    (str(ROOT / "adapters" / "m3guo" / "roi_profiles.json"), "adapters/m3guo"),
    (str(ROOT / "adapters" / "m3guo" / "heroes_knowledge.json"), "adapters/m3guo"),
    (str(ROOT / "adapters" / "m3guo" / "hero_icons.json"), "adapters/m3guo"),
    (str(ROOT / "adapters" / "m3guo" / "ai_kb"), "adapters/m3guo/ai_kb"),
    (str(ROOT / "brain" / "personas"), "brain/personas"),
    (str(ROOT / "voice" / "emergency_cache"), "voice/emergency_cache"),
]
if (ROOT / "adapters" / "m3guo" / "hero_icons").exists():
    datas.append((str(ROOT / "adapters" / "m3guo" / "hero_icons"), "adapters/m3guo/hero_icons"))
if (ROOT / "ui_bridge" / "skins").exists():
    datas.append((str(ROOT / "ui_bridge" / "skins"), "ui_bridge/skins"))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=["ui_bridge.local_pet", "core.settings_ui", "core.command_router"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["torch", "tensorflow", "matplotlib", "scipy"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="GameCoachAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    uac_admin=True,  # 自动请求管理员权限以解决 UIPI 拦截 F8 按住说话按键
)
coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=True, name="GameCoachAI")
"""


def write_spec(out_path: str | Path = "dist/game_coach.spec") -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SPEC_TEMPLATE, encoding="utf-8")
    return path


def main() -> None:
    out = write_spec()
    print(f"[OK] 已生成 PyInstaller 打包配置：{out}")
    print("请在 Windows 环境下运行：pyinstaller dist/game_coach.spec")


if __name__ == "__main__":
    main()
