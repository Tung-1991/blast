"""Block Blast Assistant — entry point.

Run from the repo root:  python app.py   (or use run.ps1)
"""
import os
import sys

# Flat imports: make core/ and ui/ importable regardless of CWD.
_ROOT = os.path.dirname(os.path.abspath(__file__))
for _sub in ("core", "ui"):
    _p = os.path.join(_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_ui_theme():
    import json
    path = os.path.join(_ROOT, "config", "settings.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh).get("ui_theme", "dark")
    except Exception:
        return "dark"


def main():
    from PySide6.QtWidgets import QApplication
    from main_window import MainWindow
    from widgets import apply_app_theme

    app = QApplication(sys.argv)
    apply_app_theme(app, dark=(_load_ui_theme() != "light"))   # soft dark by default
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
