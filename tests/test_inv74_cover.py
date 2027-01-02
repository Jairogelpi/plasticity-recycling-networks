import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "inv74_proof_components"))
from cover import check_cover  # noqa: E402

L, U, Y2 = [0, 0], [1, 1], [[0.0], [1.0]]


def test_accepts_a_partition():
    assert check_cover(L, U, [[0, 0], [1, 0]], [[0, 1], [1, 1]], Y2)


def test_rejects_leaves_outside_the_domain_with_the_right_volume():
    # Caso que aceptaba INV-73: disjuntas y volumen 4, pero sin cubrir x0 = 1.
    assert not check_cover(L, U, [[0, 0], [5, 0]], [[0, 1], [5, 1]], Y2)


def test_rejects_overlap_gap_empty_and_bad_duals():
    assert not check_cover(L, U, [[0, 0], [0, 0]], [[0, 1], [0, 1]], Y2)
    assert not check_cover(L, U, [[0, 0]], [[0, 1]], [[0.0]])
    assert not check_cover(L, U, [[0, 0], [1, 1]], [[0, 1], [1, 0]], Y2)
    assert not check_cover(L, U, [[0, 0], [1, 0]], [[0, 1], [1, 1]], [[0.0], [-1.0]])
    assert not check_cover(L, U, [[0, 0], [1, 0]], [[0, 1], [1, 1]], [[0.0], [float("nan")]])
