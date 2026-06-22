"""One-time calibration: draw the board box and the three piece boxes on a captured
screenshot. Coordinates are mapped back to full-resolution pixels."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QRect, QPoint
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from calibration import Calibration, Region

_STEPS = ["board (8x8 grid)", "LEFT piece slot", "MIDDLE piece slot", "RIGHT piece slot"]


class _Canvas(QLabel):
    def __init__(self, pixmap: QPixmap, on_change=None, parent=None):
        super().__init__(parent)
        self.base = pixmap
        self.setPixmap(pixmap)
        self.setFixedSize(pixmap.size())
        self.rects: list[QRect] = []
        self._start = None
        self._cur = None
        self.on_change = on_change

    def mousePressEvent(self, ev):
        self._start = ev.position().toPoint()
        self._cur = self._start

    def mouseMoveEvent(self, ev):
        if self._start is not None:
            self._cur = ev.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._start is not None:
            rect = QRect(self._start, ev.position().toPoint()).normalized()
            if rect.width() > 4 and rect.height() > 4 and len(self.rects) < 4:
                self.rects.append(rect)
            self._start = None
            self._cur = None
            self.update()
            if self.on_change:
                self.on_change()

    def undo(self):
        if self.rects:
            self.rects.pop()
            self.update()
            if self.on_change:
                self.on_change()

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QPainter(self)
        colors = [QColor(40, 170, 100), QColor(225, 130, 50),
                  QColor(190, 70, 160), QColor(70, 110, 200)]
        for i, r in enumerate(self.rects):
            p.setPen(QPen(colors[i % 4], 2))
            p.drawRect(r)
        if self._start is not None and self._cur is not None:
            p.setPen(QPen(QColor(0, 0, 0), 1, Qt.DashLine))
            p.drawRect(QRect(self._start, self._cur).normalized())
        p.end()


class CalibrationDialog(QDialog):
    def __init__(self, frame_bgr: np.ndarray, parent=None, max_h: int = 820):
        super().__init__(parent)
        self.setWindowTitle("Calibration — draw 4 boxes in order")
        self.full_h, self.full_w = frame_bgr.shape[:2]
        self.scale = min(1.0, max_h / self.full_h)
        disp = cv2.resize(frame_bgr, (int(self.full_w * self.scale),
                                      int(self.full_h * self.scale)))
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.canvas = _Canvas(QPixmap.fromImage(qimg), on_change=self._update_instr)

        lay = QVBoxLayout(self)
        self.instr = QLabel()
        lay.addWidget(self.instr)
        lay.addWidget(self.canvas)
        btns = QHBoxLayout()
        undo = QPushButton("Undo"); undo.clicked.connect(self._undo)
        self.save = QPushButton("Save"); self.save.clicked.connect(self.accept)
        btns.addWidget(undo); btns.addStretch(); btns.addWidget(self.save)
        lay.addLayout(btns)
        self.calibration: Calibration | None = None
        self._update_instr()

    def _undo(self):
        self.canvas.undo()
        self._update_instr()

    def _update_instr(self):
        n = len(self.canvas.rects)
        if n < 4:
            self.instr.setText(f"Draw box {n + 1}/4: {_STEPS[n]}")
            self.save.setEnabled(False)
        else:
            self.instr.setText("All 4 boxes drawn. Click Save.")
            self.save.setEnabled(True)

    def _to_region(self, r: QRect) -> Region:
        s = 1.0 / self.scale
        return Region(round(r.x() * s), round(r.y() * s),
                      round(r.width() * s), round(r.height() * s))

    def accept(self):
        if len(self.canvas.rects) == 4:
            board = self._to_region(self.canvas.rects[0])
            pieces = [self._to_region(r) for r in self.canvas.rects[1:4]]
            self.calibration = Calibration(board=board, pieces=pieces,
                                           screen_size=(self.full_w, self.full_h))
            super().accept()
