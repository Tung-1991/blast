"""Auto-play DragController: geometry math + verify/retry/self-correct orchestration
(with mocked swipe/peek/sleep — no real ADB)."""
import types

from board_state import BoardState, FILLED
from controller import DragController, SLOT_INDEX
from vision_base import VisionResult


def _move(slot, cells, clears=0):
    return types.SimpleNamespace(
        piece_slot=slot, cells=list(cells),
        clear=types.SimpleNamespace(total_lines=clears))


def _route(moves):
    return types.SimpleNamespace(moves=moves)


def _vr(filled_cells, board_region=(0, 0, 800, 800), pieces=(0, 1, 2)):
    b = BoardState.empty()
    for r, c in filled_cells:
        b.cells[r][c] = FILLED
    regions = []
    for i in range(3):
        regions.append((100 + i * 200, 900, 120, 120) if i in pieces else None)
    return VisionResult(board=b, pieces=[None, None, None], screen_state="playing",
                        confidence=1.0, board_region=board_region, piece_regions=regions)


def test_geometry_cell_center_and_centroid():
    br = (0, 0, 800, 800)             # 8x8 -> 100px cells
    assert DragController.cell_center(br, 0, 0) == (50, 50)
    assert DragController.cell_center(br, 7, 7) == (750, 750)
    assert DragController.footprint_centroid(br, [(0, 0), (0, 1)]) == (100, 50)


def test_finger_dst_applies_lift():
    dc = DragController(swipe_fn=lambda *a: None, lift=(0, -30))
    assert dc.finger_dst((0, 0, 800, 800), [(0, 0)]) == (50, 20)   # 50, 50-30


def test_play_route_all_placed():
    swipes = []
    dc = DragController(swipe_fn=lambda *a: swipes.append(a), lift=(0, 0),
                        settle_s=0, drag_ms=10)
    moves = [_move("left", [(0, 0)]), _move("middle", [(0, 1)]), _move("right", [(0, 2)])]
    state = {"filled": set(), "placed": set()}

    def swipe(*a):
        # simulate the just-dragged move landing exactly on its cells + its slot emptying
        m = moves[len(swipes)]
        swipes.append(a)
        state["filled"] |= set(m.cells)
        state["placed"].add(SLOT_INDEX[m.piece_slot])

    def peek():
        present = tuple(i for i in range(3) if i not in state["placed"])
        return _vr(state["filled"], pieces=present)
    dc.swipe = swipe
    status, reason = dc.play_route(_route(moves), _vr(set()), peek, lambda s: None)
    assert status == "done", reason
    assert len(swipes) == 3


def test_play_route_stops_on_no_board():
    dc = DragController(swipe_fn=lambda *a: None, settle_s=0, max_retry=2)
    moves = [_move("left", [(0, 0)])]

    def peek():
        return VisionResult(board=BoardState.empty(), pieces=[None] * 3,
                            screen_state="no_board", confidence=0.0)
    status, reason = dc.play_route(_route(moves), _vr(set()), peek, lambda s: None)
    assert status == "stopped"
    assert "no_board" in reason


def test_lift_self_correction_reduces_error():
    dc = DragController(swipe_fn=lambda *a: None, lift=(0.0, 0.0))
    br = (0, 0, 800, 800)
    # intended top-left cell, but it actually landed one row lower -> correct lift up
    dc._correct_lift(br, [(0, 0)], [(1, 0)], alpha=0.5)
    assert dc.lift[1] < 0          # finger should aim higher next time
