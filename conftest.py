"""Make flat imports work under pytest (adds source dirs to sys.path)."""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
for _sub in ("core", "ui"):
    _path = os.path.join(_ROOT, _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)
