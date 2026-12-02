#!/usr/bin/env bash
# ManiBox 데스크톱 앱 빌드 (PyInstaller). capstone2 conda 환경에서 실행.
#   bash build_app.sh            → dist/ManiBox.app (Mac) · dist/ManiBox/ (Linux)
set -euo pipefail
cd "$(dirname "$0")"
python -c "import PySide6" 2>/dev/null || pip install PySide6
python -c "import PyInstaller" 2>/dev/null || pip install pyinstaller
rm -rf build dist
pyinstaller --noconfirm ManiBox.spec
echo
echo "빌드 완료 → $(ls -d dist/ManiBox* | head -1)"
