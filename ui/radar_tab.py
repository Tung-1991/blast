"""Tab 1 — Radar. The play-time view: editable board + 3 pieces, and the
sequential ① → ② → ③ route with real piece footprints."""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFrame, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)

from PySide6.QtGui import QColor

import time

from assistant import strategy_label
from board_state import BoardState, Shape, cell_bit, cell_name
from score_model import DEFAULT_SCORE, step_score
from vision_base import VisionResult
from widgets import CellGrid

_CIRCLED = "①②③"
_PIECE_GOLD = QColor(232, 168, 36)   # pieces shown gold to distinguish from the board


class _PeekThread(QThread):
    """Runs the slow ADB capture + vision (controller.peek) OFF the UI thread so Auto
    doesn't freeze the window each poll. Result is read back on the UI thread."""

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.vr = None
        self.err = None

    def run(self):
        try:
            self.vr = self.controller.peek()
        except Exception as exc:        # surfaced on the UI thread
            self.err = exc


class _DragThread(QThread):
    """Runs the auto-play drag sequence (blocking swipes + re-scans) off the UI thread."""

    def __init__(self, dragctl, route, vr0, peek, sleep):
        super().__init__()
        self.dragctl = dragctl
        self.route = route
        self.vr0 = vr0
        self.peek = peek
        self.sleep = sleep
        self.status = "stopped"
        self.reason = ""

    def run(self):
        try:
            self.status, self.reason = self.dragctl.play_route(
                self.route, self.vr0, self.peek, self.sleep)
        except Exception as exc:        # surfaced on the UI thread
            self.status, self.reason = "stopped", f"lỗi kéo: {exc}"


class RadarTab(QWidget):
    def __init__(self, controller, pre_scan=None, on_scan_error=None,
                 auto_interval_ms=1500, on_toggle_theme=None, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.pre_scan = pre_scan        # callable() -> bool; sets up ADB/calibration
        self.on_scan_error = on_scan_error
        self.on_toggle_theme = on_toggle_theme   # callable() -> bool(is_dark)
        self._last_pieces = None        # last committed triplet (Auto change detection)
        self._last_board = None         # last committed board cells
        self._pending_key = None        # candidate new triplet awaiting confirmation
        self._pending_vr = None
        self._armed = True              # Auto may commit a triplet only when armed
                                        # (armed re-enables after the tray empties)
        self.dragctl = None             # DragController (set by main_window on first scan)
        self._dragging = False          # a drag sequence is in flight (auto-play)
        self._drag_thread = None
        self._flicker_strikes = 0       # consecutive unstable peeks (flicker guard)
        self._last_outcome = None       # last solved RouteOutcome (for auto-play)
        self._result_board = None       # KẾT QUẢ board (after ①②③) — carry-forward source
        self._peek_thread = None        # in-flight Auto capture (debounce)
        self._edit_paused = False       # Auto paused because the user is editing
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(int(auto_interval_ms))
        self._auto_timer.timeout.connect(self._auto_tick)
        self._build()
        self.render_mapping()

    # -- layout ------------------------------------------------------------
    def _build(self):
        root = QVBoxLayout(self)

        header = QHBoxLayout()
        self.btn_scan = QPushButton("Scan LD9")
        self.btn_gen = QPushButton("Gen Gợi Ý")
        self.btn_scan.clicked.connect(self.on_scan)
        self.btn_gen.clicked.connect(self.on_refresh)
        self.chk_auto = QCheckBox("Auto")
        self.chk_auto.setToolTip("Tự quét LD9 và gợi ý lại khi có bộ 3 block mới")
        self.chk_auto.toggled.connect(self._toggle_auto)
        self.spin_interval = QDoubleSpinBox()
        self.spin_interval.setRange(0.5, 5.0)
        self.spin_interval.setSingleStep(0.5)
        self.spin_interval.setDecimals(1)
        self.spin_interval.setValue(self._auto_timer.interval() / 1000.0)
        self.spin_interval.setSuffix(" s")
        self.spin_interval.setAlignment(Qt.AlignCenter)
        self.spin_interval.setFixedWidth(96)
        self.spin_interval.setToolTip("Auto quét mỗi bao nhiêu giây")
        self.spin_interval.valueChanged.connect(
            lambda v: self._auto_timer.setInterval(int(v * 1000)))
        header.addWidget(self.btn_scan)
        header.addWidget(self.btn_gen)
        header.addWidget(self.chk_auto)
        header.addWidget(self.spin_interval)
        header.addStretch()

        self.chk_autostrat = QCheckBox("Tự động")
        self.chk_autostrat.setToolTip("Bot tự cân combo↔thủ theo độ đầy của bàn cờ "
                                      "(thoáng→điểm cao, đầy→phòng thủ)")
        self.chk_autostrat.setChecked(self.controller.auto_strategy)
        self.chk_autostrat.toggled.connect(self._on_autostrat)
        header.addWidget(self.chk_autostrat)

        header.addWidget(QLabel("Phòng thủ"))
        self.strategy_slider = QSlider(Qt.Horizontal)
        self.strategy_slider.setMinimum(0)
        self.strategy_slider.setMaximum(4)          # 5 levels
        self.strategy_slider.setValue(round(self.controller.strategy * 4))
        self.strategy_slider.setFixedWidth(160)
        self.strategy_slider.setTickPosition(QSlider.TicksBelow)
        self.strategy_slider.setTickInterval(1)
        self.strategy_slider.setEnabled(not self.controller.auto_strategy)
        self.strategy_slider.valueChanged.connect(self._on_strategy)
        header.addWidget(self.strategy_slider)
        header.addWidget(QLabel("Điểm cao"))
        self.strategy_label = QLabel("")
        self.strategy_label.setStyleSheet("font-weight:bold; min-width:70px;")
        header.addWidget(self.strategy_label)

        self.chk_ml = QCheckBox("Mode xịn (ML)")
        self.chk_ml.setToolTip("Dùng model đã Train (cần chơi tích log rồi Train). "
                               "Chưa có thì tự dùng CPU theo thanh trượt.")
        self.chk_ml.toggled.connect(self._on_ml)
        header.addWidget(self.chk_ml)

        self.chk_carry = QCheckBox("Nối KẾT QUẢ")
        self.chk_carry.setToolTip("Lượt kế (Auto): dùng KẾT QUẢ (sau ①②③) làm bàn cờ, "
                                  "chỉ đọc 3 block mới. Nếu sai → bấm Scan LD9 để đọc lại bàn cờ thật.")
        header.addWidget(self.chk_carry)

        self.chk_play = QCheckBox("Tự chơi (thử nghiệm)")
        self.chk_play.setToolTip("THỬ NGHIỆM — bot tự kéo-thả theo gợi ý (cần Auto bật). "
                                 "Kéo qua ADB không chính xác tuyệt đối: lệch 1 ô là hết ván. "
                                 "Nên dùng để xem, vẫn nên tự đánh. Tự dừng + báo đỏ khi: "
                                 "quảng cáo/mất bàn cờ, nhấp nháy, hoặc kéo lỗi >3 lần.")
        self.chk_play.toggled.connect(self._on_toggle_play)
        header.addWidget(self.chk_play)

        self.btn_theme = QPushButton("Theme")
        self.btn_theme.setToolTip("Đổi giao diện Tối / Sáng")
        self.btn_theme.setFixedWidth(96)
        self.btn_theme.clicked.connect(self._on_toggle_theme)
        header.addWidget(self.btn_theme)
        root.addLayout(header)
        self._update_strategy_label()

        body = QHBoxLayout()

        # A. Board + B. pieces
        left = QVBoxLayout()
        board_box = QGroupBox("Current Mapping — click cells to fix")
        bl = QVBoxLayout(board_box)
        self.board_grid = CellGrid(8, 8, cell_px=34, editable=True, show_labels=True)
        self.board_grid.cellClicked.connect(self._mark_edited)
        bl.addWidget(self.board_grid, alignment=Qt.AlignCenter)
        left.addWidget(board_box)

        pieces_box = QGroupBox("Three Pieces — click cells to fix shape")
        pl = QHBoxLayout(pieces_box)
        self.piece_grids = []
        for name in ("LEFT", "MIDDLE", "RIGHT"):
            col = QVBoxLayout()
            col.addWidget(QLabel(name), alignment=Qt.AlignCenter)
            g = CellGrid(5, 5, cell_px=22, editable=True, fill_color=_PIECE_GOLD)
            g.cellClicked.connect(self._mark_edited)
            self.piece_grids.append(g)
            col.addWidget(g, alignment=Qt.AlignCenter)
            pl.addLayout(col)
        left.addWidget(pieces_box)
        left.addStretch()
        body.addLayout(left)

        # C. Route — top row: the 3 move maps (bigger). Below: the KẾT QUẢ preview.
        route_box = QGroupBox("Route ① → ② → ③")
        route_outer = QVBoxLayout(route_box)
        top_row = QHBoxLayout()
        self.route_maps = []
        self.route_captions = []
        self.route_details = []
        for i in range(3):
            col = QVBoxLayout()
            cap = QLabel(f"MOVE {_CIRCLED[i]}")
            cap.setStyleSheet("font-weight: bold;")
            m = CellGrid(8, 8, cell_px=30, editable=False, overlay_text="+")
            det = QLabel("")
            det.setWordWrap(True)
            self.route_captions.append(cap)
            self.route_maps.append(m)
            self.route_details.append(det)
            col.addWidget(cap)
            col.addWidget(m, alignment=Qt.AlignCenter)
            col.addWidget(det)
            col.addStretch()
            top_row.addLayout(col)
            if i < 2:
                line = QFrame(); line.setFrameShape(QFrame.VLine)
                top_row.addWidget(line)
        route_outer.addLayout(top_row)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine)
        route_outer.addWidget(sep)

        # Final preview below the moves: board after all three moves (+ clears).
        res_row = QHBoxLayout()
        res_col = QVBoxLayout()
        res_cap = QLabel("KẾT QUẢ (sau ①②③)")
        res_cap.setStyleSheet("font-weight: bold;")
        self.result_map = CellGrid(8, 8, cell_px=30, editable=False, overlay_text="+")
        self.result_detail = QLabel("")
        self.result_detail.setWordWrap(True)
        res_col.addWidget(res_cap)
        res_col.addWidget(self.result_map, alignment=Qt.AlignCenter)
        res_col.addWidget(self.result_detail)
        res_row.addStretch(1)
        res_row.addLayout(res_col)
        res_row.addStretch(1)
        route_outer.addLayout(res_row)
        route_outer.addStretch()
        body.addWidget(route_box)

        root.addLayout(body)

        # D. Status — fixed-height strip at the BOTTOM (header stays put; alerts show here
        # in red). Fixed height so changing messages never reflow the layout above.
        self.status = QLabel("Ready. Press Scan LD9 (or enter the board by hand).")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("padding:4px;")   # inherit palette text (light/dark)
        self.status.setFixedHeight(46)
        self.status.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        root.addWidget(self.status)

    # -- actions -----------------------------------------------------------
    def _update_strategy_label(self):
        if self.controller.auto_strategy:
            self.strategy_label.setText("Tự động")
        else:
            self.strategy_label.setText(strategy_label(self.controller.strategy))

    def _on_strategy(self, value):
        self.controller.strategy = value / 4.0
        self._update_strategy_label()

    def _on_autostrat(self, checked):
        self.controller.auto_strategy = checked
        self.strategy_slider.setEnabled(not checked)
        self._update_strategy_label()

    def _on_ml(self, checked):
        self.controller.use_ml = checked

    def set_theme_label(self, is_dark):
        self.btn_theme.setText("🌙 Tối" if is_dark else "☀ Sáng")

    def _on_toggle_theme(self):
        if self.on_toggle_theme is not None:
            self.set_theme_label(self.on_toggle_theme())

    def shutdown(self):
        """Stop Auto and wait for any in-flight worker thread (clean app exit)."""
        self._auto_timer.stop()
        for t in (self._peek_thread, self._drag_thread):
            if t is not None and t.isRunning():
                t.wait(5000)

    # -- status (single place; header labels stay fixed so the toolbar never reflows) ----
    def _set_status(self, text: str, alert: bool = False):
        self.status.setText(text)
        self.status.setStyleSheet(
            "padding:4px; color:#e0533d; font-weight:bold;" if alert else "padding:4px;")

    # -- auto-play ("Tự chơi") --------------------------------------------
    def _on_toggle_play(self, on):
        if on:
            if not self.chk_auto.isChecked():
                self.chk_auto.setChecked(True)    # auto-play rides on the Auto poll loop
            self._set_status("Tự chơi BẬT (thử nghiệm) — bot tự kéo ①②③ theo gợi ý. "
                             "Kéo lệch 1 ô là hết ván → vẫn nên tự đánh.")
        else:
            self._set_status("")

    def _stop_play(self, reason: str):
        """Trip a guard: stop auto-play, keep Auto suggest running, show a red alert
        at the bottom (header label stays fixed)."""
        self.chk_play.blockSignals(True)
        self.chk_play.setChecked(False)
        self.chk_play.blockSignals(False)
        self._set_status(f"⛔ Tự chơi DỪNG: {reason} → chơi tay (Manual). "
                         "Tích lại 'Tự chơi' để bật lại.", alert=True)

    def _maybe_autoplay(self):
        """Called right after a new round is committed+solved. If "Tự chơi" is on and we
        have a confident full 3-piece route, drag ①②③ on a worker thread."""
        if not self.chk_play.isChecked() or self.dragctl is None or self._dragging:
            return
        out = self._last_outcome
        n_pieces = sum(1 for p in self.controller.pieces if p is not None)
        if out is None or len(out.route.moves) < 3 or n_pieces < 3:
            self._set_status("Tự chơi: chưa đủ route 3 block (gần hết chỗ) — "
                             "bỏ qua lượt, chơi tay nước này.")
            return
        # Don't drag onto an uncertain board (any '?' cell) — too risky to commit a move.
        if any(v < 0 for row in self.controller.board.cells for v in row):
            self._set_status("Tự chơi: bàn cờ còn ô '?' — bỏ qua, bấm Scan/sửa rồi tiếp.")
            return
        if self.controller.board_region is None or not self.controller.piece_regions:
            return
        vr0 = VisionResult(
            board=self.controller.board, pieces=self.controller.pieces,
            screen_state="playing", confidence=1.0,
            board_region=self.controller.board_region,
            piece_regions=self.controller.piece_regions)
        self._dragging = True
        self._auto_timer.stop()                   # pause polling while dragging
        self._set_status("Tự chơi: đang kéo ①②③ …")
        t = _DragThread(self.dragctl, out.route, vr0, self.controller.peek, time.sleep)
        t.finished.connect(lambda: self._on_drag_done(t))
        self._drag_thread = t
        t.start()

    def _on_drag_done(self, t):
        self._drag_thread = None
        self._dragging = False
        if t.status == "done":
            self._set_status("Tự chơi: đã đặt xong ①②③ ✓ — chờ lượt mới.")
            self._armed = True                    # next triplet (after tray empties) re-commits
            self._pending_key = None
            if self.chk_auto.isChecked():
                self._auto_timer.start()
        else:
            self._stop_play(t.reason)             # guard tripped (no_board / lệch / retry>3)
            self._armed = True
            self._pending_key = None
            if self.chk_auto.isChecked():
                self._auto_timer.start()

    def _toggle_auto(self, on):
        if on:
            self._last_pieces = None
            self._pending_key = None
            self._pending_vr = None
            self._armed = True
            self._clear_edit_pause()
            self._auto_timer.start()
        else:
            self._auto_timer.stop()

    @staticmethod
    def _pieces_key(vr):
        return tuple(tuple(p.cells) if p else None for p in vr.pieces)

    @staticmethod
    def _board_diff(a, b):
        """Count cells that confidently differ (ignores uncertain) between two boards."""
        if a is None or b is None:
            return 999
        d = 0
        for ra, rb in zip(a, b):
            for va, vb in zip(ra, rb):
                if va >= 0 and vb >= 0 and va != vb:
                    d += 1
        return d

    def _auto_tick(self):
        # Kick the slow capture+vision onto a worker thread so the UI never freezes.
        # Debounce: skip if a peek is still in flight, while paused for editing, or while
        # an auto-play drag sequence is running.
        if self._peek_thread is not None or self._edit_paused or self._dragging:
            return
        if self.pre_scan is not None:
            try:
                if not self.pre_scan():               # runs on UI thread (may calibrate)
                    self.chk_auto.setChecked(False)
                    return
            except Exception as exc:
                self.chk_auto.setChecked(False)
                self._set_status(f"Auto off — setup failed: {exc}", alert=True)
                return
        t = _PeekThread(self.controller)
        t.finished.connect(lambda: self._on_peek_done(t))
        self._peek_thread = t
        t.start()

    def _on_peek_done(self, t):
        self._peek_thread = None
        if t.err is not None:
            self.chk_auto.setChecked(False)
            self._set_status(f"Auto off — scan failed: {t.err}", alert=True)
            return
        vr = t.vr
        if self._edit_paused or vr is None:
            return
        n_pieces = sum(1 for p in vr.pieces if p is not None)
        if n_pieces < 3 or vr.screen_state != "playing":
            # Tray not full (you're placing) / unstable screen = a round boundary.
            # Arm the next commit; the current round's reading is now locked.
            self._armed = True
            self._pending_key = None
            return
        # Tray is full (3 pieces). Within the SAME round the 3 pieces never change, so
        # once committed we IGNORE any further reads (kills mid-round flicker). Only
        # after the tray emptied (armed) do we accept a new triplet.
        if not self._armed:
            return
        pieces = self._pieces_key(vr)
        # Confirm the fresh triplet is stable across two consecutive reads before commit.
        if pieces != self._pending_key:
            self._pending_key = pieces
            self._pending_vr = vr
            return
        vr = self._pending_vr or vr               # confirmed stable
        self._pending_key = None
        self._pending_vr = None
        self._armed = False                       # locked for this round (no re-commit)
        # Carry-forward: trust the previous KẾT QUẢ as this round's board (you followed
        # the suggestion), read only the new 3 pieces. Wrong? press Scan LD9 to re-read.
        if self.chk_carry.isChecked() and self._result_board is not None:
            vr.board = BoardState(cells=[row[:] for row in self._result_board],
                                  confidence=1.0)
        self._last_pieces = self._pieces_key(vr)
        self._last_board = [row[:] for row in vr.board.cells]
        self.controller.commit(vr)                # new round -> overwrite + solve
        self.render_mapping()
        self._solve(scanned=True)
        self._maybe_autoplay()                    # "Tự chơi": drag ①②③ if enabled

    def _clear_edit_pause(self):
        if self._edit_paused:
            self._edit_paused = False
            self._set_status("")

    def _mark_edited(self, *_):
        self.controller.user_corrected = True
        # Pause Auto while editing so the next poll can't wipe the user's fix. Resumes
        # on Scan LD9 (or by toggling Auto off/on). Message goes to the bottom status —
        # the 'Auto' label stays fixed so the toolbar never reflows.
        if self.chk_auto.isChecked() and not self._edit_paused:
            self._edit_paused = True
            self._set_status("⏸ Tạm dừng Auto — đang sửa tay. Bấm Scan LD9 / Gen Gợi Ý "
                             "để chạy lại.", alert=True)

    def on_scan(self):
        if self.pre_scan is not None:
            try:
                if not self.pre_scan():
                    return
            except Exception as exc:
                self._set_status(f"Setup failed: {exc} — bạn vẫn có thể nhập tay rồi "
                                 "bấm Gen Gợi Ý.", alert=True)
                return
        try:
            vr = self.controller.peek()             # peek first; only commit if stable
        except Exception as exc:  # ADB / vision / calibration problem
            self._set_status(f"Scan failed: {exc} — nhập tay rồi bấm Gen Gợi Ý.", alert=True)
            if self.on_scan_error:
                self.on_scan_error(exc)
            return
        self._clear_edit_pause()                        # manual Scan resumes Auto
        if vr.screen_state == "no_board":
            self._set_status("Không thấy bàn cờ (quảng cáo / menu / animation?). "
                             "Vào ván rồi Scan lại — mapping cũ được giữ nguyên.")
            return                                      # don't wipe the current mapping
        if vr.screen_state != "playing":
            self._set_status("Bàn cờ đang động — chờ ổn định rồi Scan lại.")
            return
        self.controller.commit(vr)
        self._last_pieces = self._pieces_key(vr)        # keep Auto in sync
        self._last_board = [row[:] for row in vr.board.cells]
        self._pending_key = None
        self._armed = False                             # manual read locks this round
        self.render_mapping()
        self._solve(scanned=True)

    def on_refresh(self):
        self._sync_ui_to_controller()
        self._solve(scanned=False)

    # -- sync / render -----------------------------------------------------
    def _sync_ui_to_controller(self):
        self.controller.board = BoardState(cells=[row[:] for row in self.board_grid.state],
                                           confidence=1.0)
        pieces = []
        for g in self.piece_grids:
            pieces.append(Shape.from_mask(g.to_mask(), source="user"))
        self.controller.pieces = pieces

    def render_mapping(self):
        self.board_grid.set_state(self.controller.board.cells)
        for g, shape in zip(self.piece_grids, self.controller.pieces):
            grid = [[0] * 5 for _ in range(5)]
            if shape is not None:
                oy = (5 - shape.height) // 2        # centre the shape in the 5x5 preview
                ox = (5 - shape.width) // 2
                for r, c in shape.cells:
                    rr, cc = r + oy, c + ox
                    if 0 <= rr < 5 and 0 <= cc < 5:
                        grid[rr][cc] = 1
            g.set_state(grid)

    def _solve(self, scanned: bool):
        if not scanned:
            pass  # _sync already done by caller
        outcome = self.controller.compute_route()
        self._last_outcome = outcome
        self.render_route(outcome)
        self._render_status(outcome)
        # Remember the KẾT QUẢ board (after ①②③) — the carry-forward source for next round.
        route = outcome.route
        final_bb = (route.moves[-1].board_after if route.moves
                    else self.controller.board.to_bitboard())
        self._result_board = BoardState.from_bitboard(final_bb).cells
        try:
            self.controller.log_round(outcome)
        except Exception:
            pass

    def render_route(self, outcome):
        route = outcome.route
        for i in range(3):
            cap, m, det = self.route_captions[i], self.route_maps[i], self.route_details[i]
            if i < len(route.moves):
                mv = route.moves[i]
                before = BoardState.from_bitboard(mv.board_before).cells
                m.set_state(before)
                m.set_overlay({(r, c): i + 1 for r, c in mv.cells})
                cap.setText(f"MOVE {_CIRCLED[i]} — dùng {mv.piece_slot.capitalize()} piece")
                clears = []
                if mv.clear.rows:
                    clears.append(f"{mv.clear.rows} row")
                if mv.clear.cols:
                    clears.append(f"{mv.clear.cols} column")
                clear_txt = ", ".join(clears) if clears else "none"
                cells = ", ".join(cell_name(r, c) for r, c in sorted(mv.cells))
                det.setText(f"Piece: {mv.piece_slot} | Cells: {cells} | "
                            f"Expected clear: {clear_txt}")
            else:
                m.clear()
                cap.setText(f"MOVE {_CIRCLED[i]}")
                det.setText("—")

        # Final board preview (after all placed moves + clears).
        if route.moves:
            final_bb = route.moves[-1].board_after
        else:
            final_bb = self.controller.board.to_bitboard()
        self.result_map.set_state(BoardState.from_bitboard(final_bb).cells)
        placed_cells = {
            (r, c): i + 1
            for i, mv in enumerate(route.moves)
            for r, c in mv.cells
            if final_bb & cell_bit(r, c)
        }
        self.result_map.set_overlay(placed_cells)
        filled = bin(final_bb).count("1")
        total_clears = sum(m.clear.total_lines for m in route.moves)
        self.result_detail.setText(
            f"Còn {filled}/64 ô | Tổng nổ: {total_clears} hàng/cột")

    def _render_status(self, outcome):
        b = self.controller.board
        mapped = sum(1 for row in b.cells for v in row if v != -1)
        n_pieces = sum(1 for p in self.controller.pieces if p)
        route = outcome.route
        if route.full_three_piece_route:
            route_txt = f"đặt đủ {route.total_pieces} block ✓"
        elif route.placed_count == 0:
            route_txt = "⚠ KHÔNG đặt được block nào — bàn cờ kẹt (sắp thua)"
        else:
            route_txt = (f"⚠ CHỈ đặt được {route.placed_count}/{route.total_pieces} "
                         f"block — bàn cờ sắp kẹt, cân nhắc kỹ")
        total_clears = sum(m.clear.total_lines for m in route.moves)
        # Demo: projected points this triplet earns (cells + combo-aware line clears).
        combo, proj = 0, 0.0
        max_simul = 0
        for m in route.moves:
            p, combo = step_score(combo, m.clear.total_lines, len(m.shape.cells), DEFAULT_SCORE)
            proj += p
            max_simul = max(max_simul, m.clear.total_lines)
        combo_txt = f"   |   COMBO nổ {max_simul} hàng/cột 🔥" if max_simul >= 2 else ""
        mode_txt = outcome.effective_mode
        line1 = (f"Board: {mapped}/64 ({b.uncertain_count} mơ hồ)   "
                 f"Pieces: {n_pieces}/3   Mode: {mode_txt}")
        line2 = (f"Gợi ý: {route_txt}   |   Nổ dự kiến: {total_clears} hàng/cột   "
                 f"|   Điểm lượt này ~ +{proj:.0f}{combo_txt}")
        note = f"   {outcome.note}" if outcome.note else ""
        self._set_status(line1 + "\n" + line2 + note)
