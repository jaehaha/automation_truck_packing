"""공용 위젯: 카드 · 페이지 헤더 · 로그 뷰 · 이미지 뷰 · 폼 행 도우미."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPixmap, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)

from app.ui.theme import LOG_COLORS


def set_class(widget: QWidget, *names: str):
    widget.setProperty("class", " ".join(names))
    return widget


def label(text: str = "", *classes: str, wrap: bool = False) -> QLabel:
    w = QLabel(text)
    if classes:
        set_class(w, *classes)
    if wrap:
        w.setWordWrap(True)
    return w


def button(text: str, on_click=None, *classes: str, width: int | None = None) -> QPushButton:
    b = QPushButton(text)
    if classes:
        set_class(b, *classes)
    if on_click is not None:
        b.clicked.connect(on_click)
    if width is not None:
        b.setFixedWidth(width)
    b.setCursor(Qt.PointingHandCursor)
    return b


def line_edit(text: str = "", width: int | None = None, on_return=None) -> QLineEdit:
    e = QLineEdit(text)
    if width is not None:
        e.setFixedWidth(width)
    if on_return is not None:
        e.returnPressed.connect(on_return)
    return e


def hbox(*widgets, spacing: int = 8, margins=(0, 0, 0, 0), stretch_last: bool = False) -> QHBoxLayout:
    """widgets 안의 None 은 addStretch(). int 는 addSpacing()."""
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(*margins)
    for w in widgets:
        if w is None:
            lay.addStretch(1)
        elif isinstance(w, int):
            lay.addSpacing(w)
        else:
            lay.addWidget(w)
    if stretch_last:
        lay.addStretch(1)
    return lay


def row_widget(*widgets, **kw) -> QWidget:
    w = QWidget()
    w.setLayout(hbox(*widgets, **kw))
    return w


class Card(QFrame):
    """제목 있는 둥근 카드. body 레이아웃에 위젯을 추가한다."""

    def __init__(self, title: str | None = None, parent=None, spacing: int = 8):
        super().__init__(parent)
        set_class(self, "card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(16, 14, 16, 14)
        self.body.setSpacing(spacing)
        self.title_label = None
        if title:
            self.title_label = label(title.upper(), "cardTitle")
            self.body.addWidget(self.title_label)

    def set_title(self, text: str):
        if self.title_label is not None:
            self.title_label.setText(text.upper())

    def add(self, item):
        if isinstance(item, QWidget):
            self.body.addWidget(item)
        else:
            self.body.addLayout(item)
        return item


class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str = "", on_back=None, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        if on_back is not None:
            lay.addWidget(button("←  뒤로", on_back, "ghost"))
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(label(title, "pageTitle"))
        if subtitle:
            col.addWidget(label(subtitle, "pageSub"))
        lay.addLayout(col)
        lay.addStretch(1)
        self.right = QHBoxLayout()
        self.right.setSpacing(8)
        lay.addLayout(self.right)

    def add_right(self, widget: QWidget):
        self.right.addWidget(widget)


class LogView(QPlainTextEdit):
    """태그별 색이 다른 읽기 전용 로그."""

    MAX_BLOCKS = 4000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("log")
        self.setReadOnly(True)
        self.setMaximumBlockCount(self.MAX_BLOCKS)
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self._formats = {}
        for tag, color in LOG_COLORS.items():
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            self._formats[tag] = fmt

    def append_tagged(self, tag: str, text: str):
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text, self._formats.get(tag, self._formats["out"]))
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class ImageView(QLabel):
    """RGB numpy 배열이나 파일을 비율 유지로 꽉 채워 그리는 뷰. 글자만 보여 줄 수도 있다."""

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(placeholder, parent)
        set_class(self, "imageView")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(160, 100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._pixmap: QPixmap | None = None
        self._image = None   # QImage 가 참조하는 버퍼를 붙잡아 둔다

    def set_text_only(self, text: str):
        self._pixmap = None
        self._image = None
        super().setPixmap(QPixmap())
        self.setText(text)

    def set_rgb(self, array):
        h, w, _ = array.shape
        image = QImage(array.data, w, h, array.strides[0], QImage.Format_RGB888)
        self._image = array
        self._set_pixmap(QPixmap.fromImage(image))

    def set_file(self, path: str) -> bool:
        image = QImage(path)
        if image.isNull():
            return False
        self._set_pixmap(QPixmap.fromImage(image))
        return True

    def _set_pixmap(self, pixmap: QPixmap):
        self._pixmap = pixmap
        self.setText("")
        self._rescale()

    def _rescale(self):
        if self._pixmap is None or self._pixmap.isNull():
            return
        target = self.size() - QSize(8, 8)
        super().setPixmap(self._pixmap.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class KeyPad(QFrame):
    """키보드 모드 입력 영역 — 포커스를 받으면 테두리가 초록으로 바뀌고 keyPressed 를 낸다."""

    keyPressed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("kbPad")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        self.setFocus()
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        self.keyPressed.emit(event)
        event.accept()


class MenuTile(QFrame):
    """제목 + 설명이 있는 클릭 가능한 카드 (메뉴 항목)."""

    clicked = Signal()

    def __init__(self, title: str, desc: str, parent=None):
        super().__init__(parent)
        set_class(self, "card")
        self.setCursor(Qt.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(4)
        t = label(title); t.setStyleSheet("font-size: 15px; font-weight: 600;")
        lay.addWidget(t)
        lay.addWidget(label(desc, "muted"))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def enterEvent(self, event):
        self.setStyleSheet("QFrame.card { border-color: #4f8cff; }")
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.setStyleSheet("")
        super().leaveEvent(event)
