"""One sliding cone, in contact-frame order (normal, tangent 1, tangent 2).

Positive normal force is repulsive. efc_force is minus the cost gradient in
Jaref coordinates, so dforce = -h @ dJaref.
"""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as solver

_XML = """<mujoco>
  <option cone="elliptic" solver="Newton" impratio="1"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .1"/>
    <body pos="0 0 .09"><freejoint/><geom name="ball" size=".1" mass="1"/></body>
  </worldbody>
  <contact><pair geom1="floor" geom2="ball" condim="3" friction="1 2 .01 .01 .01"/></contact>
</mujoco>"""
JAREF = (1., 3., -2.)
DIRECTIONS = ((0., 1., 0.), (0., 0., 1.))


def rebuild_cone(dtype=np.float64):
    """Fresh (C model, C data, reference model, reference data, base context) for the cone."""
    mjm = mujoco.MjModel.from_xml_string(_XML)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    source.qacc[:] = 0
    source.efc_aref[:] = -np.asarray(JAREF)
    mujoco.mj_constraintUpdate(mjm, source, np.asarray(JAREF), None)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    return mjm, source, model, data, solver.init_context(model, data, data.qacc)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_base_force_and_curvature(dtype):
    """Here cost = D_normal/4 * (normal - hypot(tangent1, 2*tangent2))**2."""
    mjm, source, _, data, ctx = rebuild_cone(dtype)
    assert (source.ncon, source.nefc) == (1, 3)
    np.testing.assert_array_equal(data.efc_active, [[True, True, True]])
    np.testing.assert_array_equal(ctx.Jaref, [JAREF])
    np.testing.assert_array_equal(ctx.u, [[[1, 3, -4, 0, 0, 0]]])
    testing.assert_fields({'efc_force': ctx.efc_force}, {'efc_force': source.efc_force[None]},
                          'solve_newton@training', dtype=dtype)
    assert source.contact.mu[0] == mjm.opt.impratio == 1
    expected = source.efc_D[0] / 250 * np.array([[125, -75, 200], [-75, 109, -24], [200, -24, 464]])
    np.testing.assert_array_max_ulp(ctx.h[0, 0, :3, :3], expected.astype(dtype), maxulp=4)


@pytest.mark.parametrize('direction', DIRECTIONS, ids=['tangent1', 'tangent2'])
def test_c_force_slope(direction):
    mjm, source, model, data, ctx = rebuild_cone()
    direction = np.asarray(direction)
    target = -ctx.h[0, 0, :3, :3] @ direction
    assert target[0] != 0
    errors = []
    for step in (1/2, 1/4, 1/8, 1/16, 1/32):
        forces = []
        for offset in (-step, step):
            residual = JAREF + offset * direction
            tangent = np.linalg.norm(residual[1:] * source.contact.friction[0, :2])
            assert -tangent < residual[0] < tangent
            mujoco.mj_constraintUpdate(mjm, source, residual, None)
            np.testing.assert_array_equal(source.efc_state, mujoco.mjtConstraintState.mjCNSTRSTATE_CONE.value)
            perturbed = solver.update_constraint(model, data, replace(ctx, Jaref=residual[None]))
            testing.assert_fields({'efc_force': perturbed.efc_force}, {'efc_force': source.efc_force[None]},
                                  'solve_newton@training')
            forces.append(source.efc_force.copy())
        slope = (forces[1] - forces[0]) / (2 * step)
        assert slope[0] * target[0] > 0
        errors.append(np.abs(slope - target))
    errors = np.asarray(errors)
    assert np.all(errors[1:] < errors[:-1] / 2), errors
