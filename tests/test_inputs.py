import numpy as np
import pytest

from slatetide import _core, solve


@pytest.mark.parametrize("shape", [(3,), (4, 3), (1, 3, 2), (0, 3, 6), (3, 32769)])
def test_shape(shape):
    with pytest.raises(ValueError):
        solve(np.zeros(shape), 0)


@pytest.mark.parametrize("budget,floor", [(-1, 0), (0, -1), (0, 1.1), (np.inf, 0), (1, np.nan)])
def test_constraints(budget, floor):
    with pytest.raises(ValueError):
        solve(np.eye(3), budget, floor=floor)


def test_bad_numbers():
    for x in (np.eye(3, dtype=complex), np.full((3, 4), "a")):
        with pytest.raises(TypeError):
            solve(x, 0)
    x = np.eye(3)
    for invalid in [np.nan, np.inf, -np.inf]:
        x[0, 0] = invalid
        with pytest.raises(ValueError):
            solve(x, 1)
    x[0, :2] = [-1.79e308, 1.79e308]
    with pytest.raises(ValueError):
        solve(x, 1)
    with pytest.raises(TypeError):
        solve(np.eye(4)[:3], [1.0])


def test_log_shape_and_values():
    p = solve(np.stack([np.eye(3)] * 2), budget=2)
    for act in ([1, 1, 3], [1, 2, -1], [1, 2, 2**32], [1, 2, 2**63]):
        with pytest.raises(ValueError):
            p.ratio(
                np.asarray(act, dtype=np.uint64 if max(act) >= 2**63 else np.int64), context=0
            )
    with pytest.raises(TypeError):
        p.ratio([1, 2, 0.0], context=1)
    for act in ([0, 1, 2], [2], [], np.zeros((2, 3, 4), int)):
        with pytest.raises((TypeError, ValueError)):
            p.ratio(act)
    for context in (-1, 2, [0, 1]):
        with pytest.raises(ValueError):
            p.ratio([1, 0, 2], context=context)
    for u in [np.ones((2, 3)), np.full((2, 3), np.nan), np.full((2, 3), -0.01), np.zeros(3)]:
        with pytest.raises(ValueError):
            p.icdf(u)
    with pytest.raises(ValueError):
        p.sample(-1)
    with pytest.raises(ValueError):
        p.pullback(np.eye(3))
    with pytest.raises(ValueError):
        p.pullback(np.full(p.scores.shape, np.inf))


def test_native_buffer_mismatches():
    x = np.ones((2, 3, 5)).tobytes()
    for op, n, data, query in [
        (7, 5, x, b""),
        (0, 5, b"", b""),
        (0, 5, x[1:], b""),
        (1, 5, x, x[:-8]),
        (2, 5, x, np.zeros(3).tobytes()),
        (3, 5, x, np.array([[2, 1, 2, 3]], np.int32).tobytes()),
        (3, 5, x, np.array([1, 1, 2, 3, 0, 2, 1, 0], np.int32).tobytes()),
        (3, 5, x, b"x"),
        (0, 0, x, b""),
    ]:
        with pytest.raises(ValueError):
            _core.run(op, n, 2, 0.05, data, query)
    with pytest.raises(TypeError):
        _core.run(0, 5, 2, 0.05, bytearray(x), b"")
