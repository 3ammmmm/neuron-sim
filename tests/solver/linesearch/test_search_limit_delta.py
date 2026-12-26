from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common.reference import init_context, update_constraint
from neuron_sim.solver.linesearch.search_limit_delta import limit_delta
from tests.support import fixtures as testing


def check_rows(start, direction, alpha, signs, dtype):
    start, direction, alpha = (np.asarray(values, dtype=dtype) for values in (start, direction, alpha))
    weight = np.arange(1, start.size + 1, dtype=dtype) + 0.25
    actual = limit_delta(start, direction, weight, alpha)

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide" range="0 1"/><geom size=".1"/>
    </body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[:] = -0.01
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float64)
    data = loader.put_data(mjm, [source] * start.size, model, np.float64)
    assert data.efc_active[:, 0].all() and not data.efc_active[:, 1:].any()
    mass = data.efc_D.copy()
    mass[:, 0] = weight
    data = data.replace(efc_D=mass)
    ctx = init_context(model, data, data.qacc_smooth)

    def row_cost(residual):
        jar = ctx.Jaref.copy()
        jar[:, 0] = residual
        point = update_constraint(model, data, replace(ctx, Jaref=jar))
        np.testing.assert_array_equal(point.efc_force[:, 0] > 0, residual < 0)
        np.testing.assert_array_equal(point.gauss, 0)
        return point.cost

    end = start.astype(np.float64) + alpha.astype(np.float64) * direction.astype(np.float64)
    expected = row_cost(end) - row_cost(start.astype(np.float64))
    assert actual.shape == start.shape and actual.dtype == dtype
    testing.assert_fields({'solver_cost': actual}, {'solver_cost': expected}, 'solve_newton@training', dtype=dtype)
    np.testing.assert_array_equal(np.sign(actual), signs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_transitions(dtype):
    check_rows([-2, 1, -3, 2, -1, -2, 0], [6, -4, 2, -1, -3, 4, -2],
               [0.5, 1, 1, 0.5, 1, 0.5, 0.25], [-1, 1, -1, 0, 1, -1, 1], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_step_with_force(dtype):
    check_rows([-2], [3], [0], [0], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_small_step_with_force(dtype):
    check_rows([-1], [1], [2**-27], [-1], dtype)
