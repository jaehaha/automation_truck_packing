# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 빌드 설정 — ManiBox 데스크톱 앱 (PySide6).

    conda activate capstone2
    pip install pyinstaller
    pyinstaller ManiBox.spec            # → dist/ManiBox/ (Linux·Windows) 또는 dist/ManiBox.app (Mac)

구조: 앱 실행 파일 + _internal/ (파이썬 런타임 · 라이브러리) + _internal/project/ (이 저장소의 스크립트·모델·설정).
GUI 가 subprocess 로 띄우는 plan_moves.py / manager/main.py / sim 스크립트는 `ManiBox --run <script>` 로
같은 번들 인터프리터에서 실행된다 (app/main.py · app/core/jobs.py 참고). 그래서 conda 환경이 없는 PC 에서도 돈다.

알려진 제약
  - Mac 에서 MuJoCo 뷰어(manager/main.py 의 창)는 mjpython 이 필요해 빌드 앱 안에서는 뜨지 않는다.
    시뮬 패널(Renderer 오프스크린)은 문제없다. Linux 는 뷰어도 그대로 동작.
  - piper_sdk · python-can · pyserial 은 번들되지만 CAN 활성화(pkexec ip link …) 와 /dev 권한은 OS 설정이 필요.
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH)

# 프로젝트 스크립트·모델·설정 전체를 _internal/project 로 (캐시·빌드 산출물·저장소 메타는 제외)
EXCLUDE_DIRS = {".git", "__pycache__", "build", "dist", ".DS_Store", "app", "assets"}
EXCLUDE_SUFFIX = {".pyc", ".pyo"}
project_datas = []
for path in ROOT.rglob("*"):
    rel = path.relative_to(ROOT)
    if not path.is_file() or path.suffix in EXCLUDE_SUFFIX:
        continue
    if any(part in EXCLUDE_DIRS for part in rel.parts[:-1]) or rel.parts[0] in EXCLUDE_DIRS or rel.name == ".DS_Store":
        continue
    if rel.name in ("ManiBox.spec", "gui.py", "manibox.py"):
        continue
    project_datas.append((str(path), str(Path("project") / rel.parent)))
project_datas.append((str(ROOT / "assets"), "project/assets"))

# 네이티브 리소스가 많은 패키지는 통째로
datas, binaries, hiddenimports = list(project_datas), [], []
for pkg in ("mujoco", "cv2", "piper_sdk", "serial", "can", "scipy", "torch", "imageio", "imageio_ffmpeg", "gymnasium"):
    try:
        d, b, h = collect_all(pkg)
    except Exception:
        continue
    datas += d; binaries += b; hiddenimports += h
hiddenimports += collect_submodules("modules") + collect_submodules("manager") + collect_submodules("app")
hiddenimports += ["PySide6.QtWidgets", "PySide6.QtGui", "PySide6.QtCore"]

a = Analysis(
    ["manibox.py"],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "sv_ttk", "PyQt5", "PyQt6", "matplotlib"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="ManiBox",
    debug=False,
    strip=False,
    upx=False,
    console=False,                 # 터미널 없이 실행. 로그는 앱 안의 로그 패널로.
    icon=str(ROOT / "assets" / "icon.png") if (ROOT / "assets" / "icon.png").exists() else None,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="ManiBox")

import sys
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="ManiBox.app",
        icon=str(ROOT / "assets" / "icon.png") if (ROOT / "assets" / "icon.png").exists() else None,
        bundle_identifier="kr.ac.sogang.manibox",
        info_plist={"NSHighResolutionCapable": True, "NSCameraUsageDescription": "wrist / overview 카메라 미리보기"},
    )
