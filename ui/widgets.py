"""Reusable grid widgets for the Radar: editable board / piece grids and read-only
route maps that draw real piece footprints."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal, QRect
from PySide6.QtGui import QColor, QPainter, QFont, QPalette
from PySide6.QtWidgets import QWidget

EMPTY, FILLED, UNCERTAIN = 0, 1, -1

# Light theme (default) cell colours. `set_theme(dark=True)` swaps these in place so all
# CellGrid widgets repaint in the dark palette (filled/gold/amber stay vivid either way).
_COL_EMPTY = QColor(238, 240, 245)
_COL_FILLED = QColor(70, 110, 200)
_COL_UNCERTAIN = QColor(245, 210, 90)
_COL_GRID = QColor(180, 185, 195)
_COL_GHOST = QColor(150, 155, 165)        # board cells already filled (route maps)
_COL_LABEL = QColor(120, 125, 135)        # A-H / 1-8 axis labels
_OVERLAY_COLORS = {
    1: QColor(40, 170, 100),
    2: QColor(225, 130, 50),
    3: QColor(190, 70, 160),
}


def set_theme(dark: bool) -> None:
    """Swap the grid cell palette between light and a soft dark-grey theme."""
    global _COL_EMPTY, _COL_GRID, _COL_GHOST, _COL_LABEL
    if dark:
        _COL_EMPTY = QColor(52, 54, 60)       # soft dark grey (not glaring white)
        _COL_GRID = QColor(82, 86, 94)
        _COL_GHOST = QColor(105, 110, 122)
        _COL_LABEL = QColor(150, 155, 165)
    else:
        _COL_EMPTY = QColor(238, 240, 245)
        _COL_GRID = QColor(180, 185, 195)
        _COL_GHOST = QColor(150, 155, 165)
        _COL_LABEL = QColor(120, 125, 135)


def apply_app_theme(app, dark: bool) -> None:
    """Apply a soft dark (or default light) palette to the whole app + grid widgets."""
    set_theme(dark)
    if not dark:
        app.setPalette(QPalette())
        app.setStyleSheet("")
        return
    app.setStyle("Fusion")
    bg, base, text = QColor(37, 37, 38), QColor(46, 47, 50), QColor(220, 222, 226)
    pal = QPalette()
    pal.setColor(QPalette.Window, bg)
    pal.setColor(QPalette.WindowText, text)
    pal.setColor(QPalette.Base, base)
    pal.setColor(QPalette.AlternateBase, bg)
    pal.setColor(QPalette.Text, text)
    pal.setColor(QPalette.Button, QColor(55, 57, 61))
    pal.setColor(QPalette.ButtonText, text)
    pal.setColor(QPalette.ToolTipBase, base)
    pal.setColor(QPalette.ToolTipText, text)
    pal.setColor(QPalette.Highlight, QColor(70, 110, 200))
    pal.setColor(QPalette.HighlightedText, QColor(245, 245, 245))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(120, 122, 128))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(120, 122, 128))
    app.setPalette(pal)
    app.setStyleSheet("QGroupBox { border: 1px solid #4a4c52; border-radius: 4px; "
                      "margin-top: 8px; } QGroupBox::title { subcontrol-origin: margin; "
                      "left: 8px; padding: 0 3px; }")


class CellGrid(QWidget):
    """A rows x cols grid of cells.

    - editable: left-click toggles a cell (empty <-> filled), emitting cellClicked.
    - overlay: {(r, c): label_int} draws a colored footprint with the move number
      (used by route maps).
    """

    cellClicked = Signal(int, int)

    def __init__(self, rows: int, cols: int, cell_px: int = 36,
                 editable: bool = True, show_labels: bool = False,
                 fill_color: QColor | None = None,
                 overlay_text: str | None = None, parent=None):
        super().__init__(parent)
        self.rows = rows
        self.cols = cols
        self.cell_px = cell_px
        self.editable = editable
        self.show_labels = show_labels
        self.fill_color = fill_color or _COL_FILLED
        self.overlay_text = overlay_text
        self.state = [[EMPTY] * cols for _ in range(rows)]
        self.overlay: dict[tuple[int, int], int] = {}
        margin = 18 if show_labels else 2
        self._margin = margin
        self.setFixedSize(cols * cell_px + margin + 2, rows * cell_px + margin + 2)

    # -- data --------------------------------------------------------------
    def set_state(self, state):
        self.rows = len(state)
        self.cols = len(state[0]) if state else 0
        self.state = [row[:] for row in state]
        self.update()

    def set_overlay(self, overlay: dict):
        self.overlay = dict(overlay)
        self.update()

    def clear(self):
        self.state = [[EMPTY] * self.cols for _ in range(self.rows)]
        self.overlay = {}
        self.update()

    def to_mask(self):
        return [[1 if v == FILLED else 0 for v in row] for row in self.state]

    # -- interaction -------------------------------------------------------
    def mousePressEvent(self, ev):
        if not self.editable or ev.button() != Qt.LeftButton:
            return
        c = (ev.position().x() - self._margin) // self.cell_px
        r = (ev.position().y() - self._margin) // self.cell_px
        r, c = int(r), int(c)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            cur = self.state[r][c]
            self.state[r][c] = FILLED if cur != FILLED else EMPTY
            self.update()
            self.cellClicked.emit(r, c)

    # -- paint -------------------------------------------------------------
    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        m = self._margin
        cp = self.cell_px
        font = QFont()
        font.setPointSize(max(8, cp // 3))
        font.setBold(True)

        if self.show_labels:
            small = QFont(); small.setPointSize(8)
            p.setFont(small)
            p.setPen(_COL_LABEL)
            for c in range(self.cols):
                p.drawText(QRect(m + c * cp, 0, cp, m), Qt.AlignCenter,
                           chr(ord('A') + c))
            for r in range(self.rows):
                p.drawText(QRect(0, m + r * cp, m, cp), Qt.AlignCenter, str(r + 1))

        for r in range(self.rows):
            for c in range(self.cols):
                rect = QRect(m + c * cp, m + r * cp, cp - 1, cp - 1)
                v = self.state[r][c]
                if (r, c) in self.overlay:
                    label = self.overlay[(r, c)]
                    p.fillRect(rect, _OVERLAY_COLORS.get(label, _COL_FILLED))
                    p.setPen(Qt.white); p.setFont(font)
                    text = self.overlay_text
                    if text is None:
                        text = "①②③"[label - 1] if 1 <= label <= 3 else str(label)
                    p.drawText(rect, Qt.AlignCenter,
                               text)
                    continue
                if v == FILLED:
                    p.fillRect(rect, self.fill_color if self.editable else _COL_GHOST)
                elif v == UNCERTAIN:
                    p.fillRect(rect, _COL_UNCERTAIN)
                    p.setPen(QColor(90, 70, 20)); p.setFont(font)
                    p.drawText(rect, Qt.AlignCenter, "?")
                else:
                    p.fillRect(rect, _COL_EMPTY)
                p.setPen(_COL_GRID)
                p.drawRect(rect)
        p.end()
