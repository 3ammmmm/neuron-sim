import mujoco
import numpy as np
import pytest

from neuron_sim.contact.narrowphase.capsule_cylinder_kept_indices import kept_indices

CASES = {
    'duplicate_main': ([True] * 4, [(0, 0, 0), (0, 0, .75), (0, 0, 1.5), (0, 0, 0)]),
    'duplicate_kept': ([True] * 4, [(0, 2, 0), (0, 4, 0), (0, 2.25, 0), (0, 4.5, 0)]),
    'invalid_then_new': ([True, False, True, True], [(3, 0, 0), (0, 3, 0), (0, 3, 0), (0, 3, 0)]),
    'all_distinct': ([True] * 4, [(.75, .75, 0), (0, 3, 0), (0, 0, -3), (-2, 0, 0)]),
}


def _c_indices(main_pos, valid, pos, tolerance):
    points = np.vstack((main_pos, pos)).astype(np.float64)
    result = [0]
    for source in np.flatnonzero(valid) + 1:
        if all(mujoco.mju_dist3(points[source], points[previous]) > float(tolerance) for previous in result):
            result.append(source)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', CASES)
def test_ordered_queries(case, dtype):
    valid, offsets = CASES[case]
    main = np.array([[2, -1, 4]], dtype=dtype)
    pos = main[:, None] + np.asarray(offsets, dtype=dtype)
    valid = np.array([valid])
    tolerance = dtype(1)
    actual = kept_indices(main, valid, pos, tolerance)
    expected = _c_indices(main[0], valid[0], pos[0], tolerance)
    assert np.issubdtype(actual.dtype, np.integer)
    np.testing.assert_array_equal(actual, [expected + [-1] * (5 - len(expected))])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_batch(dtype):
    valid, offsets = zip(*CASES.values(), strict=True)
    main = np.arange(12, dtype=dtype).reshape(4, 3)
    pos = main[:, None] + np.asarray(offsets, dtype=dtype)
    valid = np.array(valid)
    valid[-1] = False
    tolerance = np.array([.125, 1, 4, .5], dtype=dtype)
    actual = kept_indices(main, valid, pos, tolerance)
    for row, origin, hit, points, scale in zip(actual, main, valid, pos, tolerance, strict=True):
        expected = _c_indices(origin, hit, points, scale)
        np.testing.assert_array_equal(row, expected + [-1] * (5 - len(expected)))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_threshold_tie(dtype):
    main = np.zeros((1, 3), dtype=dtype)
    pos = np.array([[(1, 2**-13, 0), (1.5, 0, 0), (4, 0, 0), (7, 0, 0)]], dtype=dtype)
    valid = np.ones((1, 4), dtype=bool)
    tolerance = dtype(1)
    expected = _c_indices(main[0], valid[0], pos[0], tolerance)
    legal = [expected]
    distance = mujoco.mju_dist3(main[0].astype(np.float64), pos[0, 0].astype(np.float64))
    if dtype == np.float32 and abs(distance - tolerance) <= 16 * np.finfo(dtype).eps * distance:
        alternative = valid[0].copy()
        alternative[0] = False
        legal.append(_c_indices(main[0], alternative, pos[0], tolerance))
    actual = kept_indices(main, valid, pos, tolerance)
    assert actual.shape == (1, 5)
    assert actual[0].tolist() in [indices + [-1] * (5 - len(expected)) for indices in legal]


def test_exact_threshold_float64():
    main = np.zeros((1, 3))
    pos = np.array([[(0., 3., 4.), (0., 6., 8.), (5., 6., 8.), (-6., 0., 0.)]])
    valid = np.ones((1, 4), dtype=bool)
    expected = _c_indices(main[0], valid[0], pos[0], 5.)
    np.testing.assert_array_equal(kept_indices(main, valid, pos, 5.), [expected + [-1] * (5 - len(expected))])
