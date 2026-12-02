"""색 · 글꼴 · QSS 스타일시트 (다크 테마)."""
from __future__ import annotations

from app.paths import IS_MAC

# 색
BG = "#0f1115"          # 창 바탕
SURFACE = "#171a21"     # 카드 · 사이드바
SURFACE_2 = "#1e222b"   # 입력칸 · 탭 바
BORDER = "#262b36"
TEXT = "#e6e9f0"
MUTED = "#8b93a7"
ACCENT = "#4f8cff"
ACCENT_HOVER = "#6a9dff"
OK = "#3ccf7a"
WARN = "#f0a640"
ERR = "#ff5c5c"

UI_FONT = ".AppleSystemUIFont" if IS_MAC else "Noto Sans CJK KR"
MONO_FONT = "Menlo" if IS_MAC else "Noto Sans Mono CJK KR"

LOG_COLORS = {"cmd": ACCENT, "warn": WARN, "err": ERR, "done": OK, "note": MUTED, "out": TEXT}

QSS = f"""
* {{ font-family: "{UI_FONT}"; font-size: 13px; color: {TEXT}; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QToolTip {{ background: {SURFACE_2}; border: 1px solid {BORDER}; padding: 4px 6px; }}

/* ---- 사이드바 ---- */
QWidget#sidebar {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
QLabel#brand {{ font-size: 22px; font-weight: 700; letter-spacing: 1px; }}
QLabel#brandSub {{ color: {MUTED}; font-size: 11px; }}
QPushButton.nav {{
    text-align: left; padding: 10px 14px; border: none; border-radius: 8px;
    background: transparent; color: {MUTED}; font-size: 14px;
}}
QPushButton.nav:hover {{ background: {SURFACE_2}; color: {TEXT}; }}
QPushButton.nav:checked {{ background: {ACCENT}; color: white; font-weight: 600; }}
QPushButton.nav:disabled {{ color: #4a5160; }}
QPushButton.switch {{
    text-align: left; padding: 6px 14px; border: none; border-radius: 6px;
    background: transparent; color: {MUTED}; font-size: 11px;
}}
QPushButton.switch:hover {{ color: {TEXT}; background: {SURFACE_2}; }}
QLabel.navSection {{ color: {MUTED}; font-size: 11px; font-weight: 600; padding: 12px 14px 4px 14px; letter-spacing: 1px; }}

/* ---- 상단 장치 바 ---- */
QWidget#deviceBar {{ background: {SURFACE}; border-bottom: 1px solid {BORDER}; }}
QPushButton.chip {{
    border: 1px solid {BORDER}; border-radius: 14px; padding: 5px 12px;
    background: {SURFACE_2}; color: {MUTED}; text-align: left;
}}
QPushButton.chip:hover {{ border-color: {ACCENT}; color: {TEXT}; }}
QPushButton.chip[state="on"] {{ color: {OK}; border-color: #244b35; background: #14241b; }}
QPushButton.chip[state="busy"] {{ color: {WARN}; border-color: #4a3a1e; background: #241d12; }}

/* ---- 카드 ---- */
QFrame.card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
QLabel.cardTitle {{ color: {MUTED}; font-size: 11px; font-weight: 700; letter-spacing: 1px; }}
QLabel.pageTitle {{ font-size: 22px; font-weight: 700; }}
QLabel.pageSub {{ color: {MUTED}; font-size: 13px; }}
QLabel.hero {{ font-size: 44px; font-weight: 800; letter-spacing: 2px; }}
QLabel.heroSub {{ color: {MUTED}; font-size: 15px; }}
QLabel.muted {{ color: {MUTED}; font-size: 12px; }}
QLabel.mono {{ font-family: "{MONO_FONT}"; }}
QLabel.big {{ font-size: 32px; font-weight: 700; }}
QLabel.imageView {{ background: #0a0c10; border: 1px solid {BORDER}; border-radius: 8px; color: {MUTED}; }}

/* ---- 버튼 ---- */
QPushButton {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 8px;
    padding: 7px 14px; min-height: 18px;
}}
QPushButton:hover {{ border-color: #3a4150; background: #252a35; }}
QPushButton:pressed {{ background: #12151b; }}
QPushButton:disabled {{ color: #4a5160; background: {SURFACE}; }}
QPushButton.primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton.primary:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton.primary:disabled {{ background: #27395c; border-color: #27395c; color: #7f8aa3; }}
QPushButton.danger {{ color: {ERR}; border-color: #4a2626; background: #221416; }}
QPushButton.danger:hover {{ background: #2e181b; border-color: {ERR}; }}
QPushButton.ghost {{ background: transparent; border-color: transparent; color: {MUTED}; }}
QPushButton.ghost:hover {{ background: {SURFACE_2}; color: {TEXT}; }}
QPushButton.menuTile {{
    text-align: left; padding: 18px 20px; border-radius: 12px; background: {SURFACE};
    font-size: 15px; font-weight: 600;
}}
QPushButton.menuTile:hover {{ border-color: {ACCENT}; }}
QPushButton.hero {{ padding: 14px 28px; font-size: 15px; border-radius: 10px; min-width: 150px; }}

/* ---- 입력 ---- */
QLineEdit, QComboBox, QTextEdit, QPlainTextEdit {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 8px;
    selection-background-color: {ACCENT};
}}
QLineEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: #4a5160; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER}; selection-background-color: {ACCENT}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid #3a4150; background: {SURFACE_2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QCheckBox:disabled {{ color: #4a5160; }}

/* ---- 탭 ---- */
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 10px; top: -1px; background: {SURFACE}; }}
QTabBar::tab {{
    background: transparent; color: {MUTED}; padding: 8px 18px; border: none;
    border-bottom: 2px solid transparent; margin-right: 4px;
}}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}

/* ---- 진행 바 · 스크롤 ---- */
QProgressBar {{ background: {SURFACE_2}; border: none; border-radius: 4px; height: 8px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #2c3340; border-radius: 5px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: #3a4150; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #2c3340; border-radius: 5px; min-width: 24px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

/* ---- 로그 ---- */
QPlainTextEdit#log {{ font-family: "{MONO_FONT}"; font-size: 12px; background: #0a0c10; border-radius: 8px; }}

/* ---- 키 입력 패드 ---- */
QFrame#kbPad {{ background: {SURFACE_2}; border: 2px solid {BORDER}; border-radius: 10px; }}
QFrame#kbPad:focus {{ border-color: {OK}; }}

QMessageBox {{ background: {SURFACE}; }}
QMessageBox QLabel {{ color: {TEXT}; }}
QSplitter::handle {{ background: transparent; }}
"""
