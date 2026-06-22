# Architecture

The app is split into a **deterministic core** (CPU, always available) and an optional
**learned layer** (GPU/torch, used by Adaptive mode and Train). The UI talks to a single
`AssistantController`.

```
LDPlayer 9 ──ADB──> CaptureService ──> VisionBase (deterministic) ─┐
                                        VisionModel (trained, opt) ─┴─> BoardState + 3 Shapes
                                                                          │ (user can edit = truth)
                                                                          v
                                           AssistantController ──> Solver (bitboard rules, CPU)
                                                                          │
                                              Exact: Heuristic.board_value ┤
                                           Adaptive: AdaptiveEvaluator ────┘ (learned value + next-piece)
                                                                          v
                                                                    Route ①②③ ──> RadarTab
                                                                          │
                                                                       Logger (SQLite) ──> Trainer ──> ModelRegistry
```

## Modules (`core/`)

| Module | Responsibility |
|---|---|
| `board_state.py` | 8×8 bitboard helpers; `Shape` (trim/normalize); `BoardState` (0/1/-1). |
| `solver.py` | Rule engine: legality, apply, **row+col clears**, placement enumeration, `solve_three_pieces` (all 6 orderings, optional beam). Returns `Route`/`Move`. |
| `heuristic.py` | Fixed deterministic board value: flexibility (stress shapes), open region, room for 3×3 / 1×5, penalties for holes/dead corners/density. Used as the Exact terminal scorer. |
| `shape_library.py` | Loads `default_shapes.json` + user shapes; match/normalize; `Add Shape`. |
| `adb_client.py` | Resolve adb (config → PATH → LDPlayer dirs), `connect 127.0.0.1:5555`, screencap to memory. **Read-only.** |
| `capture_service.py` | Decode PNG → BGR; region crops; `LiveScanner` (multi-frame stability → vision). |
| `calibration.py` | Board + 3 piece-slot geometry, cell rects, save/load, rescale, best-effort guess. |
| `vision_base.py` | Deterministic OpenCV recognition (adaptive Otsu thresholds = theme independent); uncertain cells → `?`. |
| `vision_model.py` | Optional CUDA CNN for board occupancy (Adaptive cross-check). Lazy torch. |
| `adaptive_evaluator.py` | Learned board-value + next-piece distribution; `board_value` scorer; `refine_route`. Lazy torch; `ready=False` → falls back to heuristic. |
| `logger.py` | SQLite round logging; verified-label flags; stats for the Train tab. |
| `trainer.py` | `Train` pipeline: value model (distill heuristic + survival), next-piece distribution, validation, propose to registry. Lazy torch. |
| `model_registry.py` | Per-kind active checkpoint; **activates only when validation improves**; history. |
| `assistant.py` | `AssistantController`: holds state, hard split between `scan()` (ADB) and `refresh()`/`compute_route()` (no ADB); user edits = truth; logging. |

## UI (`ui/`)

| Module | Responsibility |
|---|---|
| `widgets.py` | `CellGrid` — editable board/piece grids and read-only route maps with footprint overlays. |
| `radar_tab.py` | Tab 1: Scan / Refresh / Mode; editable board + 3 pieces; sequential `①②③` route + status. |
| `shape_train_tab.py` | Tab 2: shape library previews, Add Shape, Train (background thread) + stats. |
| `calibration_dialog.py` | One-time draw-4-boxes calibration over a screenshot. |
| `main_window.py` | Wires config/services/tabs; ADB + calibration setup on first scan; reloads models after Train. |

## Key invariants

- The solver core is pure rules; ML only scores/ranks. Legality is always CPU-enforced.
- Pieces are never rotated by the app (orientations are distinct library entries).
- `Refresh Gợi Ý` never touches ADB; `Scan LD9` is the only capture path.
- User edits in the Radar override vision and are used as-is by the solver.
- Adaptive degrades to Exact (with a visible note) whenever torch or a checkpoint is missing.

## Performance notes

- `solve_three_pieces` memoizes on `(board, remaining_slots)`, which collapses the 6
  orderings that reach the same board. For responsiveness the UI passes `beam_width`
  (default 16); tests use exhaustive search (`beam_width=None`).
- The heuristic's flexibility term enumerates a stress-shape set; this dominates solve
  time on near-empty boards but is fast on realistic, partially-filled boards.
