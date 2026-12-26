import mujoco
import numpy as np
import pytest

from neuron_sim.solver.cg.cg_search_direction import cg_search_direction


def _reference(grad, gradold, Mgrad, Mgradold, search):
    graddif = grad - gradold
    dy = mujoco.mju_dot(search, graddif)
    if dy < mujoco.mjMINVAL:
        branch, beta = 'restart', 0.
    else:
        curvature = mujoco.mju_dot(graddif, Mgrad - Mgradold) / dy
        raw = (mujoco.mju_dot(graddif, Mgrad) - 2 * curvature * mujoco.mju_dot(search, grad)) / dy
        scale = mujoco.mju_norm(search) * min(0.01, mujoco.mju_norm(grad))
        lower = -1 / max(mujoco.mjMINVAL, scale)
        branch, beta = ('bound', lower) if raw < lower else ('ordinary', raw)
    return branch, beta, -Mgrad + beta * search


CASES = [
    ('restart', [(1, 2), (1, 2), (3, 4), (1, 2), (2, 1)], 0, (-3, -4)),
    ('ordinary', [(-1, 2), (-2, 2), (0, 3), (-1, 3), (2, 0)], 1, (2, -3)),
    ('bound', [(128, 0), (127, 0), (128, 0), (127, 0), (2, 0)], -50, (-228, 0)),
    ('bound', [(1/256, 0), (0, 0), (512, 0), (0, 0), (2, 0)], -128, (-768, 0)),
]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('indices', [(0,), (1,), (2,), (3,), (2, 0, 3, 1)],
                         ids=['restart', 'ordinary', 'bound', 'small-grad-bound', 'mixed'])
def test_search_direction(dtype, indices):
    rows = np.array([CASES[index][1] for index in indices], dtype=dtype)
    with np.errstate(divide='raise', invalid='raise'):
        beta, search = cg_search_direction(*rows.transpose(1, 0, 2))
    assert beta.shape == (len(indices),) and search.shape == (len(indices), 2)
    assert beta.dtype == search.dtype == dtype
    for env, index in enumerate(indices):
        branch, coefficient, direction = _reference(*np.array(CASES[index][1], dtype=np.float64))
        assert (branch, coefficient) == (CASES[index][0], CASES[index][2])
        np.testing.assert_array_equal(direction, CASES[index][3])
        assert beta[env] == coefficient
        np.testing.assert_array_equal(search[env], direction)


def test_float32_restart_before_promotion():
    rows = np.array([[(1, -2**24), (-2**24, 0), (0, -1), (0, 0), (1, 1)]], dtype=np.float32)
    assert _reference(*rows[0].astype(np.float64))[0] == 'ordinary'
    beta, search = cg_search_direction(*rows.transpose(1, 0, 2))
    np.testing.assert_array_equal(beta, [0])
    np.testing.assert_array_equal(search, [[0, 1]])
