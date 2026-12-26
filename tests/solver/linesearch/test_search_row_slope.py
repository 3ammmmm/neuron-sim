import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope

XML = """
<mujoco>
  <worldbody><body>
    <joint name="x" type="slide" axis="1 0 0"/>
    <joint name="y" type="slide" axis="0 1 0"/>
    <joint name="z" type="slide" axis="0 0 1"/>
    <geom type="sphere" size="0.1"/>
  </body></worldbody>
  <equality>
    <joint joint1="x" joint2="y" polycoef="0 2 0 0 0"/>
    <joint joint1="y" joint2="z" polycoef="0 -0.5 0 0 0"/>
  </equality>
</mujoco>
"""


def jac_vec(model, state, vector):
    product = np.empty(state.nefc)
    mujoco.mj_mulJacVec(model, state, product, vector.astype(np.float64))
    return product


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('directions, enabled', [
    pytest.param([[0, 0.5, 0]], [[1, 1]], id='single-column'),
    pytest.param([[1, -2, 0.5]], [[1, 1]], id='multi-column'),
    pytest.param([[1, -2, 0.5], [-1, 1, 4], [0, 0, 0], [1, 2, 3]],
                 [[1, 1], [0, 1], [1, 0], [0, 0]], id='mixed-batch'),
])
def test_search_row_slope(dtype, directions, enabled):
    mjm = mujoco.MjModel.from_xml_string(XML)
    states = []
    for mask in enabled:
        state = mujoco.MjData(mjm)
        state.eq_active[:] = mask
        mujoco.mj_forward(mjm, state)
        states.append(state)
    data = loader.put_data(mjm, states, loader.put_model(mjm).cast(dtype), dtype)
    search = np.array(directions, dtype=dtype)
    np.testing.assert_array_equal(data.efc_active, enabled)
    rows = np.where(data.efc_active[..., None], data.efc_J, dtype(8))
    actual = search_row_slope(rows, data.efc_active, search)
    assert actual.shape == (len(states), 2) and actual.dtype == dtype
    np.testing.assert_array_equal(actual[~data.efc_active], 0)

    base = np.array([0.25, -1, 2])
    step = 0.5
    for slopes, direction, state in zip(actual, search, states, strict=True):
        active = slopes[state.efc_id]
        np.testing.assert_array_equal(active, jac_vec(mjm, state, direction))
        start = jac_vec(mjm, state, base) - state.efc_aref
        end = jac_vec(mjm, state, base + step * direction) - state.efc_aref
        np.testing.assert_array_equal(active, (end - start) / step)
