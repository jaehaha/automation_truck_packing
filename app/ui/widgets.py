"""공용 위젯: 카드 · 페이지 헤더 · 로그 뷰 · 이미지 뷰 · 폼 행 도우미."""
from __future__ import annotations

from PySide6.QtCore import QMimeData, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QImage, QPixmap, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QLayout, QLineEdit, QPlainTextEdit, QPushButton,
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


# ---------- 드래그로 옮기는 블럭 (함수 호출 테스트 Pack / Unpack / 대기 줄) ----------
BLOCK_MIME = "application/x-manibox-block"


class BlockButton(QPushButton):
    """누르면 clicked, 더블클릭하면 doubleClicked, 끌면 block_id 를 BlockRow 로 옮긴다."""

    doubleClicked = Signal()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.doubleClicked.emit()
        event.accept()

    def __init__(self, text: str, block_id: str):
        super().__init__(text)
        self.block_id = block_id
        self._press = None
        self.setCursor(Qt.OpenHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._press = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._press is None or (event.position().toPoint() - self._press).manhattanLength() < QApplication.startDragDistance():
            return super().mouseMoveEvent(event)
        self._press = None
        self.setDown(False)   # 끌기 시작 → 클릭으로 치지 않는다
        mime = QMimeData()
        mime.setData(BLOCK_MIME, self.block_id.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.setHotSpot(event.position().toPoint())
        drag.exec(Qt.MoveAction)

    def mouseReleaseEvent(self, event):
        self._press = None
        super().mouseReleaseEvent(event)


class FlowLayout(QLayout):
    """왼쪽부터 채우다 폭이 차면 다음 줄로 (가로 폭 고정, 아래로 늘어난다)."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self._items, self._sp = [], spacing

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for it in self._items:
            size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _place(self, rect, move):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = r.x(), r.y(), 0
        for it in self._items:
            hint = it.sizeHint()
            if x + hint.width() > r.right() + 1 and line_h > 0:
                x, y, line_h = r.x(), y + line_h + self._sp, 0
            if move:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._sp
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()


class BlockRow(QFrame):
    """BlockButton 을 놓을 수 있는 칸 — 폭이 차면 아래 줄로 넘어간다. 놓으면 on_drop(row_key, block_id, index) — index = 놓은 자리 앞의 블럭 수."""

    def __init__(self, key: str, on_drop):
        super().__init__()
        self.key, self.on_drop = key, on_drop
        self.setObjectName("blockRow")
        self.setAcceptDrops(True)
        self.lay = FlowLayout(self)
        self.lay.setContentsMargins(6, 4, 6, 4)
        self.setMinimumHeight(44)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # 블럭 수와 상관없이 가로 폭은 바깥이 정한다

    def set_blocks(self, buttons):
        while self.lay.count():
            w = self.lay.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        for b in buttons:
            self.lay.addWidget(b)
        self.lay.invalidate()

    def blocks(self):
        return [self.lay.itemAt(i).widget() for i in range(self.lay.count())]

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(BLOCK_MIME):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat(BLOCK_MIME):
            event.acceptProposedAction()

    def index_at(self, x, y) -> int:
        """이 칸 안 (x, y) 에 끼워 넣을 자리 = 그 앞에 있는 블럭 수."""
        return sum(1 for b in self.blocks() if b.geometry().bottom() < y
                   or (b.geometry().top() <= y and b.geometry().center().x() < x))

    def dropEvent(self, event):
        block_id = bytes(event.mimeData().data(BLOCK_MIME)).decode("utf-8")
        index = self.index_at(event.position().x(), event.position().y())
        event.acceptProposedAction()
        self.on_drop(self.key, block_id, index)
