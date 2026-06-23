# Block Blast Assistant (LDPlayer 9)

A local **assistant** for the Block Blast puzzle game running in **LDPlayer 9**. It
reads the screen over ADB, recognizes the 8×8 board and the three current pieces, and
shows you the best placement route `① → ② → ③`. **You still drag the blocks yourself**
— the app never taps or drags into the game.

- Strong deterministic solver (bitboard, full enumeration, all 6 piece orderings,
  row/column clears) + a survival/high-score heuristic.
- Editable radar: fix any cell the vision got wrong; your edits are the source of truth.
- **Tự động (default ON)** — the bot auto-balances combo vs survival by how full the
  board is: push combos (Điểm cao) while there's room, pull back to survival (Phòng thủ)
  as it fills. This is how strong players actually play (combo *and* breathing room).
- A **strategy slider** (5 levels, used when Tự động is off): from **Phòng thủ** (survival)
  to **Điểm cao** (combo). Drag it to fix the balance manually; it interpolates the
  heuristic weights. Deterministic CPU, always looks ahead.
- **Mode xịn (ML)** — a checkbox that switches to a model you train from your own logged
  games (board-value + next-piece, vision CNN). Until a model is trained it falls back
  to the slider (deterministic CPU) and says so.
- GPU (CUDA) is used only for Mode xịn training/inference; the slider modes are pure CPU
  and run fine with no GPU.

## Requirements

- Windows + LDPlayer 9 with ADB enabled.
- Python 3.11+ (tested on 3.13). NVIDIA GPU optional (recommended for Adaptive/Train;
  this build targets RTX 50-series via the CUDA **cu128** wheels).

## Install

Use the bundled `blastvenv` (or any Python 3.11+):

```powershell
.\blastvenv\Scripts\python.exe -m pip install -r requirements.txt
# GPU (Adaptive/Train) — PyTorch CUDA cu128 for RTX 50-series:
.\blastvenv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Skip the torch line for a CPU-only install (Exact mode still works fully).

## Connect LDPlayer over ADB

This build connects to **`127.0.0.1:5555`** by default. In LDPlayer 9 enable ADB
(Settings → Other settings → ADB debugging → "Open local connection"), then make sure
an `adb` is reachable. Set the path once in `config/settings.json` if `adb` is not on
PATH (e.g. point `adb_path` at the `adb.exe` shipped with LDPlayer):

```json
"adb": { "adb_path": "D:\\LDPlayer\\LDPlayer9\\adb.exe", "serial": "127.0.0.1:5555" }
```

Test manually if needed:

```powershell
adb connect 127.0.0.1:5555
adb devices
```

## Run

```powershell
.\blastvenv\Scripts\python.exe app.py
```

### Calibration

`config/settings.json` ships with a calibration for a **1080×1920** LDPlayer window
(validated against a real frame), so Scan works out of the box at that resolution. If
LDPlayer runs at a different size the boxes are rescaled proportionally.

To re-draw the boxes precisely, set `calibration.board` to `null` in
`config/settings.json` (or delete the `calibration` block). The next **Scan LD9**
captures a screenshot and opens the one-time dialog: draw **4 boxes in order** — the
8×8 board, then the LEFT, MIDDLE, and RIGHT piece slots — and they're saved back.

## Using it (Radar tab)

- Pick a **Mode** (1 Nhanh / 2 Sâu / 3 Học) with the radio buttons.
- **Scan LD9** — capture from LDPlayer, recognize the board + 3 pieces, then generate the route.
- **Gen Gợi Ý** — re-generate from the board/pieces currently shown (including your manual
  edits) **without** capturing again.
- **Auto** — poll LDPlayer every ~1.5s and auto-regenerate when a new triplet appears, so
  you don't press Scan every round. The board box is auto-detected each scan, so it adapts
  to themes/layouts that move the board.
- **Theme button** (🌙 Tối / ☀ Sáng) — toggle the dark/light UI live; the choice is saved
  to `config/settings.json` (`"ui_theme"`).
- Click any **board cell** to toggle empty/filled, or fix a **piece** mini-grid. Cells the
  vision is unsure about show `?`. Then press **Gen Gợi Ý**.
- The route shows three sequential 8×8 maps with the real piece footprints (`①②③`); each
  map reflects the board after the previous placement and any clears. The line below shows
  whether all 3 fit, expected clears, and the board score.

## Shape Library & Train tab

- **Shape Library** — the standard Block Blast pieces (every orientation; the game never
  rotates). **Add Shape** opens a 5×5 editor for any missing shape (auto-trimmed, saved
  to `config/user_shapes.json`). The solver accepts arbitrary shapes regardless.
- **Train** (for Mode 3) — runs only when you click it. Trains a board-value model (and
  rebuilds the next-piece distribution) from your **logged** games, validates against a
  held-out split, and activates the new checkpoint **only if it beats the current one**.
  Vision-model training needs real captured frames (collected as you play). Status shows
  verified rounds, vision samples, the active model, and the last validation result.

## How it decides (modes)

All modes share the same pipeline: ADB → vision → board + 3 piece masks → **CPU bitboard
solver** (every ordering + clears, the final legality gate) → score → route. They differ
only in how a resulting board is *scored*:

- **Mode 1 · Phòng thủ**: survival-weighted heuristic (high open-space/flexibility, heavy
  density penalty) + look-ahead. Stays alive longest.
- **Mode 2 · Điểm cao**: score-weighted heuristic (rewards near-complete lines, tolerates
  density to pack/combo) + look-ahead. The look-ahead is skipped while the board is wide
  open (no danger yet), so it stays snappy early.
- **Mode 3 · Học**: a trained value model scores boards and a learned next-piece
  distribution informs the search; a vision CNN cross-checks recognition on hard themes.
  The model never invents moves — the CPU solver still gates legality.

## Data & privacy

Everything is local. Rounds are logged to `data/logs/rounds.sqlite`; models live in
`data/models/`. No cloud, no account, no telemetry, no auto-clicking.

## Tests

```powershell
.\blastvenv\Scripts\python.exe -m pytest -q
```

## Project layout

See `docs/architecture.md`.
