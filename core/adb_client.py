"""ADB access for LDPlayer 9.

Mainly screen capture (the assistant). The optional "Tự chơi" (auto-play) mode also
issues touch drags via ``input swipe`` — only when the user explicitly enables that
toggle. adb is resolved from config -> PATH -> common LDPlayer install dirs, then
``adb connect 127.0.0.1:5555`` is issued before use.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

# Common LDPlayer 9 install locations (adb.exe ships with the emulator).
_LD_DIRS = [
    r"C:\LDPlayer\LDPlayer9", r"D:\LDPlayer\LDPlayer9",
    r"C:\Program Files\LDPlayer\LDPlayer9", r"D:\Program Files\LDPlayer\LDPlayer9",
    r"C:\ChangZhi\LDPlayer9", r"D:\ChangZhi\LDPlayer9",
    r"C:\leidian\LDPlayer9", r"D:\leidian\LDPlayer9",
    r"E:\Tools\LD9\LDPlayer\LDPlayer9",
]

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class ADBError(RuntimeError):
    pass


def resolve_adb(configured: str | None = None) -> str:
    """Find a usable adb executable, or raise with a clear remediation message."""
    candidates: list[str] = []
    if configured and configured not in ("adb", "adb.exe"):
        candidates.append(configured)
    found = shutil.which(configured or "adb")
    if found:
        candidates.append(found)
    for d in _LD_DIRS:
        candidates.append(os.path.join(d, "adb.exe"))
    for path in candidates:
        if path and os.path.exists(path):
            return path
        if path and shutil.which(path):
            return shutil.which(path)
    raise ADBError(
        "adb not found. Set adb.adb_path in config/settings.json to the full path of "
        "adb.exe (e.g. the one shipped with LDPlayer 9), or add adb to PATH."
    )


@dataclass
class ADBClient:
    adb_path: str = "adb"
    serial: str = "127.0.0.1:5555"

    def __post_init__(self):
        self.adb_path = resolve_adb(self.adb_path)

    def _run(self, args: list[str], binary: bool = False, timeout: int = 20):
        proc = subprocess.run(
            [self.adb_path, *args],
            capture_output=True,
            timeout=timeout,
            creationflags=_CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace").strip()
            raise ADBError(f"adb {' '.join(args)} failed: {err}")
        return proc.stdout if binary else proc.stdout.decode("utf-8", "replace")

    def connect(self, targets: list[str] | None = None) -> str:
        """Try to connect to the LDPlayer ADB TCP endpoint(s)."""
        targets = targets or [self.serial]
        last = ""
        for t in targets:
            try:
                last = self._run(["connect", t])
                if "connected" in last.lower() or "already" in last.lower():
                    self.serial = t
                    return last.strip()
            except ADBError as exc:
                last = str(exc)
        return last.strip()

    def list_devices(self) -> list[str]:
        out = self._run(["devices"])
        devices = []
        for line in out.splitlines()[1:]:
            line = line.strip()
            if line and "\t" in line:
                serial, state = line.split("\t", 1)
                if state.strip() == "device":
                    devices.append(serial.strip())
        return devices

    def screencap_png(self) -> bytes:
        """Raw PNG bytes of the current screen (decoded in memory by caller)."""
        return self._run(["-s", self.serial, "exec-out", "screencap", "-p"],
                         binary=True, timeout=30)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 320) -> None:
        """Touch-drag from (x1,y1) to (x2,y2) over duration_ms. Used by auto-play to drag
        a piece from the tray onto the board. Long enough that the game reads it as a drag
        (not a flick)."""
        self._run(["-s", self.serial, "shell", "input", "swipe",
                   str(int(x1)), str(int(y1)), str(int(x2)), str(int(y2)),
                   str(int(duration_ms))], timeout=15)

    def is_available(self) -> bool:
        try:
            self.list_devices()
            return True
        except (ADBError, subprocess.SubprocessError):
            return False
