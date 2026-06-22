"""Shape library: load/save the known Block Blast pieces and user-added shapes.

The library is for preview, sanity-checking vision output, and storing odd shapes.
The solver never depends on it — it accepts arbitrary masks. Every orientation is a
separate entry because Block Blast does not rotate pieces.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from board_state import Shape

_CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "config")
DEFAULT_SHAPES_PATH = os.path.join(_CONFIG_DIR, "default_shapes.json")
USER_SHAPES_PATH = os.path.join(_CONFIG_DIR, "user_shapes.json")


@dataclass
class LibraryEntry:
    name: str
    shape: Shape
    builtin: bool = True


class ShapeLibrary:
    def __init__(self):
        self.entries: list[LibraryEntry] = []
        self._keys: set[tuple] = set()

    # -- loading -----------------------------------------------------------
    @staticmethod
    def load(default_path: str = DEFAULT_SHAPES_PATH,
             user_path: str = USER_SHAPES_PATH) -> "ShapeLibrary":
        lib = ShapeLibrary()
        lib._load_file(default_path, builtin=True)
        if os.path.exists(user_path):
            lib._load_file(user_path, builtin=False)
        return lib

    def _load_file(self, path: str, builtin: bool) -> None:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for item in data.get("shapes", []):
            shape = Shape.from_mask(item["cells"], source="library",
                                    name=item.get("name"))
            if shape is not None:
                self._add_entry(LibraryEntry(name=item.get("name", "?"),
                                             shape=shape, builtin=builtin))

    def _add_entry(self, entry: LibraryEntry) -> bool:
        key = entry.shape.normalized_key()
        if key in self._keys:
            return False
        self._keys.add(key)
        self.entries.append(entry)
        return True

    # -- queries -----------------------------------------------------------
    def __len__(self) -> int:
        return len(self.entries)

    def shapes(self) -> list[Shape]:
        return [e.shape for e in self.entries]

    def match(self, shape: Shape) -> LibraryEntry | None:
        """Return the library entry equal to ``shape`` (after normalization)."""
        key = shape.normalized_key()
        for e in self.entries:
            if e.shape.normalized_key() == key:
                return e
        return None

    def is_known(self, shape: Shape) -> bool:
        return self.match(shape) is not None

    # -- mutation ----------------------------------------------------------
    def add_shape(self, mask, name: str | None = None,
                  user_path: str = USER_SHAPES_PATH) -> LibraryEntry | None:
        """Trim + normalize a hand-drawn mask, store it, persist user shapes."""
        shape = Shape.from_mask(mask, source="user", name=name)
        if shape is None:
            return None
        if self.is_known(shape):
            return self.match(shape)
        entry = LibraryEntry(name=name or f"custom_{len(self.entries)}",
                             shape=shape, builtin=False)
        self._add_entry(entry)
        self._save_user_shapes(user_path)
        return entry

    def _save_user_shapes(self, user_path: str) -> None:
        custom = [e for e in self.entries if not e.builtin]
        data = {"shapes": [{"name": e.name, "cells": e.shape.to_matrix()}
                           for e in custom]}
        os.makedirs(os.path.dirname(user_path), exist_ok=True)
        with open(user_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
