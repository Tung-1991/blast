"""Main window: wires config, backend services, and the two tabs together."""
from __future__ import annotations

import json
import os

from PySide6.QtWidgets import QDialog, QMainWindow, QMessageBox, QTabWidget

from adaptive_evaluator import AdaptiveEvaluator
from assistant import AssistantController
from calibration import Calibration, guess_calibration
from heuristic import Heuristic
from logger import GameLogger
from model_registry import ModelRegistry, DEFAULT_MODELS_DIR
from shape_library import ShapeLibrary
from trainer import train_all
from vision_base import VisionConfig

from calibration_dialog import CalibrationDialog
from radar_tab import RadarTab
from shape_train_tab import ShapeTrainTab

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(_ROOT, "config", "settings.json")
_NEXTPIECE_PATH = os.path.join(DEFAULT_MODELS_DIR, "nextpiece.json")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Block Blast Assistant — LDPlayer 9")
        self.resize(1180, 820)

        self.settings = self._load_settings()
        self.library = ShapeLibrary.load()
        self.logger = GameLogger()
        self.registry = ModelRegistry()
        self.vision_cfg = self._vision_cfg()

        active_value = self.registry.get_active("value")
        self.adaptive = AdaptiveEvaluator(
            value_model_path=active_value.path if active_value else None,
            nextpiece_path=_NEXTPIECE_PATH if os.path.exists(_NEXTPIECE_PATH) else None,
            heuristic=Heuristic(),
        )

        scfg = self.settings.get("solver", {})
        self.controller = AssistantController(
            adaptive=self.adaptive,
            logger=self.logger,
            strategy=self.settings.get("strategy", 0.75),
            auto_strategy=self.settings.get("auto_strategy", True),
            use_ml=self.settings.get("use_ml", False),
            beam_width=scfg.get("beam_width", 16),
        )

        self.calibration = Calibration.from_dict(self.settings.get("calibration"))
        self._capture = None    # built lazily on first scan

        self._dark = self.settings.get("ui_theme", "dark") != "light"
        tabs = QTabWidget()
        self.radar = RadarTab(
            self.controller, pre_scan=self._pre_scan,
            auto_interval_ms=self.settings.get("auto_interval_ms", 1500),
            on_toggle_theme=self.toggle_theme)
        self.radar.set_theme_label(self._dark)
        self.train_tab = ShapeTrainTab(self.library, self.logger, self.registry,
                                       train_fn=self._train)
        tabs.addTab(self.radar, "Radar")
        tabs.addTab(self.train_tab, "Shape Library & Train")
        self.setCentralWidget(tabs)

    # -- config ------------------------------------------------------------
    def _load_settings(self) -> dict:
        if os.path.exists(SETTINGS_PATH):
            with open(SETTINGS_PATH, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    def _save_settings(self):
        with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
            json.dump(self.settings, fh, indent=2)

    def _vision_cfg(self) -> VisionConfig:
        v = self.settings.get("vision", {})
        return VisionConfig(
            fill_threshold=v.get("fill_threshold", 0.34),
            uncertain_band=v.get("uncertain_band", 0.12),
        )

    # -- scan setup (ADB + calibration) -----------------------------------
    def _ensure_capture(self):
        if self._capture is not None:
            return self._capture
        from adb_client import ADBClient
        from capture_service import CaptureService
        adb_cfg = self.settings.get("adb", {})
        adb = ADBClient(adb_path=adb_cfg.get("adb_path", "adb"),
                        serial=adb_cfg.get("serial", "127.0.0.1:5555"))
        if adb_cfg.get("auto_connect", True):
            adb.connect(adb_cfg.get("connect_targets"))
        self._capture = CaptureService(adb)
        return self._capture

    def _calib_provider(self, width: int, height: int) -> Calibration:
        if self.calibration is None:
            calib, _conf = guess_calibration(width, height)
            return calib
        return self.calibration.rescaled_to(width, height)

    def _pre_scan(self) -> bool:
        """Ensure ADB + calibration are ready, then attach the live scanner."""
        from capture_service import LiveScanner
        capture = self._ensure_capture()
        if self.calibration is None:
            frame = capture.capture()  # may raise -> surfaced by RadarTab
            dlg = CalibrationDialog(frame.image, parent=self)
            if dlg.exec() != QDialog.Accepted or dlg.calibration is None:
                QMessageBox.information(self, "Calibration",
                                        "Calibration cancelled. Scan needs the board "
                                        "and 3 piece boxes.")
                return False
            self.calibration = dlg.calibration
            self.settings["calibration"] = self.calibration.to_dict()
            self._save_settings()

        stability = self.settings.get("vision", {}).get("stability_frames", 1)
        self.controller.scanner = LiveScanner(
            capture, self._calib_provider, self.vision_cfg, stability_frames=stability,
            library=self.library)
        if self.radar.dragctl is None:
            self.radar.dragctl = self._build_dragctl(capture)
        return True

    def _build_dragctl(self, capture):
        """DragController for "Tự chơi" auto-play. Lift (drop offset) loads from settings
        and self-calibrates as it plays."""
        from controller import DragController
        inp = self.settings.get("input", {})
        lift = tuple(inp.get("lift", [0.0, 0.0]))
        return DragController(
            capture.adb.swipe, lift=lift, save_lift=self._save_lift,
            settle_s=inp.get("settle_s", 0.55), drag_ms=inp.get("drag_ms", 320),
            max_retry=inp.get("max_retry", 3))

    def _save_lift(self, lift):
        self.settings.setdefault("input", {})["lift"] = [round(float(lift[0]), 1),
                                                         round(float(lift[1]), 1)]
        self._save_settings()

    def toggle_theme(self) -> bool:
        """Flip dark/light at runtime, persist it, and repaint every widget. Returns
        the new is_dark state (for the button label)."""
        from PySide6.QtWidgets import QApplication, QWidget
        from widgets import apply_app_theme
        self._dark = not self._dark
        apply_app_theme(QApplication.instance(), self._dark)
        self.settings["ui_theme"] = "dark" if self._dark else "light"
        self._save_settings()
        for w in self.findChildren(QWidget):     # CellGrids read module colours -> repaint
            w.update()
        self.update()
        return self._dark

    def closeEvent(self, event):
        """Clean shutdown: stop the Auto thread before the window is destroyed."""
        try:
            self.radar.shutdown()
        except Exception:
            pass
        super().closeEvent(event)

    # -- train -------------------------------------------------------------
    def _train(self, progress):
        result = train_all(self.logger, self.registry, progress=progress)
        # Reload adaptive models so the new checkpoint is used immediately.
        active_value = self.registry.get_active("value")
        self.adaptive = AdaptiveEvaluator(
            value_model_path=active_value.path if active_value else None,
            nextpiece_path=_NEXTPIECE_PATH if os.path.exists(_NEXTPIECE_PATH) else None,
            heuristic=Heuristic(),
        )
        self.controller.adaptive = self.adaptive
        return result
