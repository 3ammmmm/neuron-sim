from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.search_limit_derivatives import limit_derivatives
from neuron_sim.solver.core.solver_common.reference import init_context, update_constraint


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def limit_problem(request):
    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/>
      <body><joint type="slide" range="-1 1"/><geom size=".1"/></body>
    </body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source, source], model, dtype)
    np.testing.assert_array_equal(data.efc_active, [[False, True]] * 2)
    np.testing.assert_array_equal(data.efc_J[:, 1], [[0, -1]] * 2)
    return model, data


@pytest.mark.parametrize('rows', [
    [(-2, 6, .5, 1.25, 0, 0, 0), (1, -4, 1, 2.25, 6.75, 27, 36)],
    [(-3, 2, 1, 3.25, 3.25, -6.5, 13), (2, -1, .5, 4.25, 0, 0, 0)],
    [(-2, 4, .5, 6.25, 0, 0, 0), (0, -2, .25, 7.25, 3.625, 7.25, 29)],
], ids=['crossing', 'unchanged', 'at-boundary'])
def test_trial_derivatives(limit_problem, rows):
    model, data = limit_problem
    start, direction, alpha, weight, force, slope, curvature = np.asarray(rows, dtype=data.dtype).T
    row = 1
    weights = data.efc_D.copy()
    weights[:, row] = weight
    data = data.replace(efc_D=weights)
    search = np.column_stack((np.ones_like(direction), -direction))
    jac = data.efc_J[:, row]
    projected = np.einsum('ev,ev->e', jac, search)
    first, second = limit_derivatives(start, projected, weight, alpha)

    ctx = init_context(model, data, data.qacc_smooth)
    residual = ctx.Jaref.copy()
    residual[:, row] = start + alpha * direction
    trial = update_constraint(model, data, replace(ctx, Jaref=residual))
    expected_force = np.column_stack((np.zeros_like(force), force))
    testing.assert_fields({'efc_force': trial.efc_force}, {'efc_force': expected_force},
                          'solve_newton@training', dtype=data.dtype)
    np.testing.assert_array_equal(first, -trial.efc_force[:, row] * projected)

    active_weight = np.where(trial.active[:, row], data.efc_D[:, row], 0)
    hessian = np.einsum('ei,e,ej->eij', jac, active_weight, jac)
    np.testing.assert_array_equal(second, np.einsum('ei,eij,ej->e', search, hessian, search))
    np.testing.assert_array_equal(first, slope, strict=True)
    np.testing.assert_array_equal(second, curvature, strict=True)
