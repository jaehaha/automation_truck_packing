"""색 · 글꼴 · QSS 스타일시트. 개발자 화면은 다크 (QSS), 기본 모드 화면은 라이트 (QSS_LIGHT)."""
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

DARK = {'JOINT_BG': '#5a606b', 'JOINT_HOVER': '#6a717d', 'JOINT_TEXT': '#f2f4f7', 'LOG_TEXT': '#e6e9f0', 'BG': '#0f1115', 'SURFACE': '#171a21', 'SURFACE_2': '#1e222b', 'BORDER': '#262b36', 'TEXT': '#e6e9f0', 'MUTED': '#8b93a7', 'ACCENT': '#4f8cff', 'ACCENT_HOVER': '#6a9dff', 'OK': '#3ccf7a', 'WARN': '#f0a640', 'ERR': '#ff5c5c', 'DIM': '#4a5160', 'OK_BORDER': '#244b35', 'OK_BG': '#14241b', 'WARN_BORDER': '#4a3a1e', 'WARN_BG': '#241d12', 'DEEP': '#0a0c10', 'BORDER_2': '#3a4150', 'HOVER': '#252a35', 'PRESSED': '#12151b', 'ACCENT_DIM': '#27395c', 'ACCENT_DIM_TEXT': '#7f8aa3', 'ERR_BORDER': '#4a2626', 'ERR_BG': '#221416', 'ERR_HOVER': '#2e181b', 'SCROLL': '#2c3340'}
# 기본 모드 (라이트). 로그·영상 칸(DEEP) 은 로그 글자색(LOG_COLORS) 이 다크 기준이라 어둡게 둔다.
LIGHT = {'JOINT_BG': '#d4d7dd', 'JOINT_HOVER': '#c6cad2', 'JOINT_TEXT': '#2f3542', 'LOG_TEXT': '#e6e9f0', 'BG': '#f5f6f8', 'SURFACE': '#ffffff', 'SURFACE_2': '#eef0f4', 'BORDER': '#d9dde5', 'TEXT': '#1c2230', 'MUTED': '#5f6878', 'ACCENT': '#3b78f0', 'ACCENT_HOVER': '#5a8ef5', 'OK': '#1f9d55', 'WARN': '#c77a12', 'ERR': '#d93636', 'DIM': '#a9b0bd', 'OK_BORDER': '#a8dcbc', 'OK_BG': '#e8f6ee', 'WARN_BORDER': '#ecc98f', 'WARN_BG': '#fdf3e3', 'DEEP': '#0a0c10', 'BORDER_2': '#bfc5d0', 'HOVER': '#e3e6ec', 'PRESSED': '#d5d9e1', 'ACCENT_DIM': '#b8ccf5', 'ACCENT_DIM_TEXT': '#ffffff', 'ERR_BORDER': '#efb3b3', 'ERR_BG': '#fdecec', 'ERR_HOVER': '#fadcdc', 'SCROLL': '#c3c9d4'}


def _qss(p: dict) -> str:
    return f"""
* {{ font-family: "{UI_FONT}"; font-size: 13px; color: {p['TEXT']}; }}
QMainWindow, QWidget#root {{ background: {p['BG']}; }}
QToolTip {{ background: {p['SURFACE_2']}; border: 1px solid {p['BORDER']}; padding: 4px 6px; }}

/* ---- 사이드바 ---- */
QWidget#sidebar {{ background: {p['SURFACE']}; border-right: 1px solid {p['BORDER']}; }}
QLabel#brand {{ font-size: 22px; font-weight: 700; letter-spacing: 1px; }}
QLabel#brandSub {{ color: {p['MUTED']}; font-size: 11px; }}
QPushButton.nav {{
    text-align: left; padding: 10px 14px; border: none; border-radius: 8px;
    background: transparent; color: {p['MUTED']}; font-size: 14px;
}}
QPushButton.nav:hover {{ background: {p['SURFACE_2']}; color: {p['TEXT']}; }}
QPushButton.nav:checked {{ background: {p['ACCENT']}; color: white; font-weight: 600; }}
QPushButton.nav:disabled {{ color: {p['DIM']}; }}
QPushButton.switch {{
    text-align: left; padding: 6px 14px; border: none; border-radius: 6px;
    background: transparent; color: {p['MUTED']}; font-size: 11px;
}}
QPushButton.switch:hover {{ color: {p['TEXT']}; background: {p['SURFACE_2']}; }}
QLabel.navSection {{ color: {p['MUTED']}; font-size: 11px; font-weight: 600; padding: 12px 14px 4px 14px; letter-spacing: 1px; }}

/* ---- 상단 장치 바 ---- */
QWidget#deviceBar {{ background: {p['SURFACE']}; border-bottom: 1px solid {p['BORDER']}; }}
QPushButton.chip {{
    border: 1px solid {p['BORDER']}; border-radius: 14px; padding: 5px 12px;
    background: {p['SURFACE_2']}; color: {p['MUTED']}; text-align: left;
}}
QPushButton.chip:hover {{ border-color: {p['ACCENT']}; color: {p['TEXT']}; }}
QPushButton.chip[state="on"] {{ color: {p['OK']}; border-color: {p['OK_BORDER']}; background: {p['OK_BG']}; }}
QPushButton.chip[state="busy"] {{ color: {p['WARN']}; border-color: {p['WARN_BORDER']}; background: {p['WARN_BG']}; }}

/* ---- 카드 ---- */
QFrame.card {{ background: {p['SURFACE']}; border: 1px solid {p['BORDER']}; border-radius: 12px; }}
QLabel.cardTitle {{ color: {p['MUTED']}; font-size: 11px; font-weight: 700; letter-spacing: 1px; }}
QLabel.pageTitle {{ font-size: 22px; font-weight: 700; }}
QLabel.pageSub {{ color: {p['MUTED']}; font-size: 13px; }}
QLabel.hero {{ font-size: 44px; font-weight: 800; letter-spacing: 2px; }}
QLabel.heroSub {{ color: {p['MUTED']}; font-size: 15px; }}
QLabel.muted {{ color: {p['MUTED']}; font-size: 12px; }}
QLabel.mono {{ font-family: "{MONO_FONT}"; }}
QLabel.big {{ font-size: 32px; font-weight: 700; }}
QLabel.imageView {{ background: {p['DEEP']}; border: 1px solid {p['BORDER']}; border-radius: 8px; color: {p['MUTED']}; }}

/* ---- 버튼 ---- */
QPushButton {{
    background: {p['SURFACE_2']}; border: 1px solid {p['BORDER']}; border-radius: 8px;
    padding: 7px 14px; min-height: 18px;
}}
QPushButton:hover {{ border-color: {p['BORDER_2']}; background: {p['HOVER']}; }}
QPushButton:pressed {{ background: {p['PRESSED']}; }}
QPushButton:disabled {{ color: {p['DIM']}; background: {p['SURFACE']}; }}
QPushButton.primary {{ background: {p['ACCENT']}; border-color: {p['ACCENT']}; color: white; font-weight: 600; }}
QPushButton.primary:hover {{ background: {p['ACCENT_HOVER']}; border-color: {p['ACCENT_HOVER']}; }}
QPushButton.primary:disabled {{ background: {p['ACCENT_DIM']}; border-color: {p['ACCENT_DIM']}; color: {p['ACCENT_DIM_TEXT']}; }}
QPushButton.danger {{ color: {p['ERR']}; border-color: {p['ERR_BORDER']}; background: {p['ERR_BG']}; }}
QPushButton.danger:hover {{ background: {p['ERR_HOVER']}; border-color: {p['ERR']}; }}
QFrame#blockRow {{ background: {p['BG']}; border: 1px dashed {p['BORDER_2']}; border-radius: 8px; }}
QPushButton.joint {{ background: {p['JOINT_BG']}; border-color: {p['JOINT_BG']}; color: {p['JOINT_TEXT']}; }}
QPushButton.joint:hover {{ background: {p['JOINT_HOVER']}; border-color: {p['JOINT_HOVER']}; }}
QPushButton[selected="true"], QPushButton[selected="true"]:hover {{ border: 2px solid #ffffff; }}
QPushButton.ghost {{ background: transparent; border-color: transparent; color: {p['MUTED']}; }}
QPushButton.ghost:hover {{ background: {p['SURFACE_2']}; color: {p['TEXT']}; }}
QPushButton.menuTile {{
    text-align: left; padding: 18px 20px; border-radius: 12px; background: {p['SURFACE']};
    font-size: 15px; font-weight: 600;
}}
QPushButton.menuTile:hover {{ border-color: {p['ACCENT']}; }}
QPushButton.hero {{ padding: 14px 28px; font-size: 15px; border-radius: 10px; min-width: 150px; }}

/* ---- 입력 ---- */
QLineEdit, QComboBox, QTextEdit, QPlainTextEdit {{
    background: {p['SURFACE_2']}; border: 1px solid {p['BORDER']}; border-radius: 8px; padding: 6px 8px;
    selection-background-color: {p['ACCENT']};
}}
QLineEdit:focus, QComboBox:focus {{ border-color: {p['ACCENT']}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {p['DIM']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {p['SURFACE_2']}; border: 1px solid {p['BORDER']}; selection-background-color: {p['ACCENT']}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {p['BORDER_2']}; background: {p['SURFACE_2']}; }}
QCheckBox::indicator:checked {{ background: {p['ACCENT']}; border-color: {p['ACCENT']}; }}
QCheckBox:disabled {{ color: {p['DIM']}; }}

/* ---- 탭 ---- */
QTabWidget::pane {{ border: 1px solid {p['BORDER']}; border-radius: 10px; top: -1px; background: {p['SURFACE']}; }}
QTabWidget QScrollArea, QTabWidget QScrollArea > QWidget > QWidget {{ background: transparent; }}
QTabBar::tab {{
    background: transparent; color: {p['MUTED']}; padding: 8px 18px; border: none;
    border-bottom: 2px solid transparent; margin-right: 4px;
}}
QTabBar::tab:selected {{ color: {p['TEXT']}; border-bottom: 2px solid {p['ACCENT']}; }}
QTabBar::tab:hover {{ color: {p['TEXT']}; }}

/* ---- 진행 바 · 스크롤 ---- */
QProgressBar {{ background: {p['SURFACE_2']}; border: none; border-radius: 4px; height: 8px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {p['ACCENT']}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {p['SCROLL']}; border-radius: 5px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {p['BORDER_2']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {p['SCROLL']}; border-radius: 5px; min-width: 24px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

/* ---- 로그 ---- */
QPlainTextEdit#log {{ font-family: "{MONO_FONT}"; font-size: 12px; background: {p['DEEP']}; border-radius: 8px; color: {p['LOG_TEXT']}; }}

/* ---- 키 입력 패드 ---- */
QFrame#kbPad {{ background: {p['SURFACE_2']}; border: 2px solid {p['BORDER']}; border-radius: 10px; }}
QFrame#kbPad:focus {{ border-color: {p['OK']}; }}

QMenu {{ background: {p['SURFACE_2']}; border: 1px solid {p['BORDER']}; border-radius: 8px; padding: 4px; }}
QMenu::item {{ padding: 6px 18px 6px 28px; border-radius: 6px; }}
QMenu::item:selected {{ background: {p['ACCENT']}; color: white; }}
QMessageBox {{ background: {p['SURFACE']}; }}
QDialog {{ background: {p['SURFACE']}; }}
QDialog QCheckBox {{ color: {p['TEXT']}; }}
QMessageBox QLabel {{ color: {p['TEXT']}; }}
QSplitter::handle {{ background: transparent; }}
"""


QSS = _qss(DARK)
QSS_LIGHT = _qss(LIGHT)
