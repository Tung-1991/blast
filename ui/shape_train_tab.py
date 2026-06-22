"""Tab 2 — Shape Library & Train."""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from widgets import CellGrid


class _AddShapeDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Shape")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Draw the shape (click cells). It is trimmed on save."))
        self.grid = CellGrid(5, 5, cell_px=34, editable=True)
        lay.addWidget(self.grid, alignment=Qt.AlignCenter)
        row = QHBoxLayout()
        row.addWidget(QLabel("Name:"))
        self.name = QLineEdit()
        row.addWidget(self.name)
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def mask(self):
        return self.grid.to_mask()


class _TrainWorker(QThread):
    progress = Signal(str)
    done = Signal(dict)

    def __init__(self, train_fn):
        super().__init__()
        self.train_fn = train_fn

    def run(self):
        try:
            result = self.train_fn(lambda m: self.progress.emit(m))
        except Exception as exc:  # pragma: no cover - surfaced in UI
            self.progress.emit(f"Training error: {exc}")
            result = {"error": str(exc)}
        self.done.emit(result)


class ShapeTrainTab(QWidget):
    def __init__(self, library, logger, registry, train_fn, parent=None):
        super().__init__(parent)
        self.library = library
        self.logger = logger
        self.registry = registry
        self.train_fn = train_fn       # callable(progress_cb) -> dict
        self._worker = None
        self._build()
        self.refresh_library()
        self.refresh_stats()

    def _build(self):
        root = QHBoxLayout(self)

        lib_box = QGroupBox("Shape Library")
        lb = QVBoxLayout(lib_box)
        add = QPushButton("Add Shape")
        add.clicked.connect(self.on_add_shape)
        lb.addWidget(add)
        self.lib_container = QWidget()
        self.lib_grid = QGridLayout(self.lib_container)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setWidget(self.lib_container)
        lb.addWidget(scroll)
        root.addWidget(lib_box, 2)

        train_box = QGroupBox("Train")
        tb = QVBoxLayout(train_box)
        self.btn_train = QPushButton("Train")
        self.btn_train.clicked.connect(self.on_train)
        tb.addWidget(self.btn_train)
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        tb.addWidget(self.stats)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        tb.addWidget(self.log_view)
        root.addWidget(train_box, 1)

    # -- library -----------------------------------------------------------
    def refresh_library(self):
        while self.lib_grid.count():
            item = self.lib_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for i, entry in enumerate(self.library.entries):
            cell = QVBoxLayout()
            g = CellGrid(entry.shape.height, entry.shape.width, cell_px=14,
                         editable=False)
            g.set_state(entry.shape.to_matrix())
            holder = QWidget(); hl = QVBoxLayout(holder)
            hl.addWidget(g, alignment=Qt.AlignCenter)
            tag = "" if entry.builtin else " *"
            hl.addWidget(QLabel(entry.name + tag), alignment=Qt.AlignCenter)
            self.lib_grid.addWidget(holder, i // 6, i % 6)

    def on_add_shape(self):
        dlg = _AddShapeDialog(self)
        if dlg.exec() == QDialog.Accepted:
            entry = self.library.add_shape(dlg.mask(), name=dlg.name.text() or None)
            if entry is None:
                self.log_view.appendPlainText("Empty shape ignored.")
            else:
                self.log_view.appendPlainText(f"Added shape '{entry.name}'.")
                self.refresh_library()

    # -- train -------------------------------------------------------------
    def refresh_stats(self):
        rounds = self.logger.count_rounds() if self.logger else 0
        verified = self.logger.count_verified() if self.logger else 0
        vision = self.logger.count_vision_samples() if self.logger else 0
        active = self.registry.get_active("value")
        cur = active.version if active else "chưa có (đang dùng CPU heuristic)"
        self.stats.setText(
            f"Verified rounds: {verified:,} / {rounds:,}\n"
            f"Vision samples: {vision:,}\n"
            f"Current model: {cur}\n"
            f"Last validation: {self.registry.last_validation_message()}"
        )

    def on_train(self):
        self.btn_train.setEnabled(False)
        self.log_view.appendPlainText("Training started...")
        self._worker = _TrainWorker(self.train_fn)
        self._worker.progress.connect(lambda m: self.log_view.appendPlainText(m))
        self._worker.done.connect(self._train_done)
        self._worker.start()

    def _train_done(self, result):
        self.btn_train.setEnabled(True)
        self.log_view.appendPlainText("Training finished.")
        self.refresh_stats()
