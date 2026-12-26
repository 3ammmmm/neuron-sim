from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic
from tests.solver.core.test_newton_cone_cross_term import JAREF
from tests.solver.newton.test_newton_mass_base import product


@pytest.fixture
def contact():
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="elliptic" solver="Newton" impratio="1"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
        <body pos="0 0 .14"><freejoint/><geom name="ball" pos="0 0 -.05" size=".1" mass="1"/></body>
      </worldbody><contact><pair geom1="floor" geom2="ball" condim="3" friction="1 2 .01 .01 .01"/></contact>
    </mujoco>''')
    source = mujoco.MjData(model)
    mujoco.mj_forward(model, source)
    assert (source.ncon, source.nefc) == (1, 3)
    return model, source


@pytest.mark.parametrize('axis', [0, 1], ids=['x', 'y'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tangent_switch(contact, axis, dtype):
    mjm, source = contact
    model = loader.put_model(mjm).cast(dtype)
    states = mujoco.mjtConstraintState
    zones = (states.mjCNSTRSTATE_CONE, states.mjCNSTRSTATE_SATISFIED, states.mjCNSTRSTATE_QUADRATIC)
    residuals = np.array([JAREF, (JAREF[0], 0., 0.), (-1., 0., 0.)])
    data = loader.put_data(mjm, [source] * len(zones), model, dtype)
    raw = data.M.copy()
    ctx = _solver.init_context(model, data, data.qacc)
    ctx = _solver.update_constraint(model, data, replace(ctx, Jaref=residuals.astype(dtype)))
    block = mass_elliptic(model, data, ctx)

    direction = np.eye(mjm.nv)[axis]
    jacobian = source.efc_J.reshape(3, mjm.nv)
    row_direction = jacobian @ direction
    assert row_direction[0] == 0 and np.count_nonzero(row_direction) == 1
    mass_column = product(mjm, source, direction)
    expected = []
    step = 2.**-16
    for env, (residual, zone) in enumerate(zip(residuals, zones, strict=True)):
        forces = []
        for offset in (-step, step):
            sample = residual + offset * row_direction
            mujoco.mj_constraintUpdate(mjm, source, sample, None)
            np.testing.assert_array_equal(source.efc_state, zone.value)
            jar = ctx.Jaref.copy()
            jar[env] = sample
            updated = _solver.update_constraint(model, data, replace(ctx, Jaref=jar))
            testing.assert_fields({'efc_force': updated.efc_force[env]}, {'efc_force': source.efc_force},
                                  'solve_newton@training', dtype=dtype)
            forces.append(source.efc_force.copy())
        slope = (forces[1] - forces[0]) / (2 * step)
        contact_column = -jacobian.T @ slope
        if zone == states.mjCNSTRSTATE_CONE:
            assert slope[0] != 0
            assert np.any((mass_column[3:] != 0) & (contact_column[3:] != 0))
        if zone == states.mjCNSTRSTATE_SATISFIED:
            np.testing.assert_array_equal(contact_column, 0)
        expected.append(mass_column + contact_column)
    actual = block @ direction.astype(dtype)
    testing.assert_fields({'M': actual}, {'M': np.stack(expected)}, 'crb', dtype=dtype)
    np.testing.assert_array_equal(data.M, raw)
