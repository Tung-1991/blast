from board_state import Shape
from shape_library import ShapeLibrary


def test_trim_and_normalize():
    mask = [
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    shape = Shape.from_mask(mask, source="user")
    assert shape is not None
    # Trimmed to a 2x3 T anchored at (0,0).
    assert shape.width == 3
    assert shape.height == 2
    assert set(shape.cells) == {(0, 1), (1, 0), (1, 1), (1, 2)}


def test_empty_mask_returns_none():
    assert Shape.from_mask([[0, 0], [0, 0]]) is None


def test_to_matrix_roundtrip():
    shape = Shape.from_mask([[1, 0], [1, 1]])
    assert shape.to_matrix() == [[1, 0], [1, 1]]


def test_default_library_loads_full_set():
    lib = ShapeLibrary.load()
    # All the staples must be present.
    assert len(lib) >= 35
    by_name = {e.name: e for e in lib.entries}
    for name in ("1x1", "1x5", "3x3", "plus", "bigL_0", "T_up", "S_h", "Z_v"):
        assert name in by_name


def test_library_matches_normalized_shape():
    lib = ShapeLibrary.load()
    plus = Shape.from_mask([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    entry = lib.match(plus)
    assert entry is not None
    assert entry.name == "plus"


def test_add_user_shape_persists_and_reloads(tmp_path):
    user_path = str(tmp_path / "user_shapes.json")
    lib = ShapeLibrary.load(user_path=user_path)
    n_before = len(lib)
    weird = [[1, 0, 1], [1, 1, 1]]  # not in the default set
    entry = lib.add_shape(weird, name="weird_u", user_path=user_path)
    assert entry is not None
    assert len(lib) == n_before + 1

    reloaded = ShapeLibrary.load(user_path=user_path)
    assert reloaded.is_known(Shape.from_mask(weird))
