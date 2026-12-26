import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.cg.cg_next_search_input import cg_next_search_input
from tests.solver.linesearch.test_search_row_slope import XML, jac_vec


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv, changed', [(1, 0), (2, 0), (2, 1)])
def test_next_search_input(dtype, nenv, changed):
    model = mujoco.MjModel.from_xml_string(XML)
    states = []
    for enabled in [(1, 1), (0, 1)][:nenv]:
        state = mujoco.MjData(model)
        state.eq_active[:] = enabled
        mujoco.mj_forward(model, state)
        states.append(state)
    data = loader.put_data(model, states, loader.put_model(model).cast(dtype), dtype)
    rows = np.where(data.efc_active[..., None], data.efc_J, dtype(8))
    old_search = np.array([(2, 0, 1), (0, 2, 4)][:nenv], dtype=dtype)
    Mgrad = np.array([(1, 2, 4), (3, -1, 0)][:nenv], dtype=dtype)
    ordinary = np.array([(4, -3, 2), (2, 3, -2)][:nenv], dtype=dtype)
    restart = np.array([True, False][:nenv])

    def checked_slopes(flags):
        expected = np.zeros(rows.shape[:2], dtype=dtype)
        for env, state in enumerate(states):
            selected = -Mgrad[env] if flags[env] else ordinary[env]
            slopes = jac_vec(model, state, selected)
            assert np.any(slopes != jac_vec(model, state, old_search[env]))
            expected[env, state.efc_id] = slopes
        actual = cg_next_search_input(rows, data.efc_active, old_search, flags, Mgrad, ordinary)
        np.testing.assert_array_equal(actual, expected, strict=True)
        return actual

    before = checked_slopes(restart)
    restart[changed] = not restart[changed]
    after = checked_slopes(restart)
    assert np.any(before[changed] != after[changed])
    unchanged = np.arange(nenv) != changed
    np.testing.assert_array_equal(before[unchanged], after[unchanged])
