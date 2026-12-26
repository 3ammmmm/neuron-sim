# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: mixed PrimalSearch trial checks.
"""Compare mixed Newton derivatives with C forces and the trial-point cone Hessian."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.linesearch_derivative_sum.reference import linesearch_derivative_sum
from neuron_sim.solver.linesearch.ls_elliptic_derivatives import elliptic_derivatives
from neuron_sim.solver.linesearch.ls_equality_derivatives import ls_equality_derivatives
from neuron_sim.solver.newton_directions.newton_eq_cone_direction.reference import eq_cone_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m
from tests.solver.linesearch.test_search_row_slope import jac_vec

KEY = 'solve_newton@training'


def reference(mjm, source, start, search, alpha):
    direction = search.astype(np.float64)
    trial = start.astype(np.float64) + float(alpha) * direction
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    gauss = direction @ (mass @ trial - source.qfrc_smooth), direction @ mass @ direction

    rate = jac_vec(mjm, source, direction)
    residual = jac_vec(mjm, source, trial) - source.efc_aref
    mujoco.mj_constraintUpdate(mjm, source, residual, None)
    equality = -source.efc_force[:3] @ rate[:3], source.efc_D[:3] @ rate[:3]**2

    assert np.all(source.efc_state[3:] == mujoco.mjtConstraintState.mjCNSTRSTATE_CONE)
    friction = source.contact[0].friction[:2]
    tangent = friction * residual[4:]
    velocity = friction * rate[4:]
    length = np.linalg.norm(tangent)
    assert length > 0 and rate[3] != 0 and np.any(velocity)
    radial = tangent @ velocity / length
    bend = (velocity @ velocity - radial**2) / length
    mu = friction[0] / np.sqrt(mjm.opt.impratio)
    weight = source.efc_D[3] / (1 + mu**2)
    curvature = weight * (rate[3] - radial)**2 + source.efc_force[3] * bend
    cone = -source.efc_force[3:] @ rate[3:], curvature
    return np.array([gauss, equality, cone])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('steps', [(.0625, .25), (.125, .375), (.25, .5), (.375, .3125), (.5, .625), (.625, .4375)])
def test_mixed_trial_derivatives(dtype, steps, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="elliptic" solver="Newton" impratio="1"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .125"/>
        <body name="ball" pos="0 0 .15625"><freejoint/>
          <geom name="sphere" pos="0 0 -.0625" size=".125" mass="1024"/></body>
      </worldbody><contact><pair geom1="floor" geom2="sphere" condim="3" friction="1 2 .01 .01 .01"/></contact>
      <equality><connect body1="ball" anchor="0 0 .25"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert (source.ncon, source.contact.efc_address[0], source.nefc) == (1, 3, 6)
    source.efc_aref[:] = [-.25, .5, 2, -1, -3, 2]
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source, source], model, dtype)
    assert data.efc_active.all()
    shared = data.efc_J[:, :3].any(axis=1) & data.efc_J[:, 3:].any(axis=1)
    assert shared.any(axis=1).all()
    start = np.array([[0, 0, 0, 0, 0, 0], [-.5, -4, -2, 4, 6.5, 0]], dtype=dtype)
    alpha = np.array(steps, dtype=dtype)
    ctx = init_context(model, data, start)
    np.testing.assert_array_equal(ctx.active[:, 3], [False, True])
    grad = newton_generalized_gradient(model, data, start, ctx.efc_force).grad
    search, rate = eq_cone_direction(model, data, ctx, grad)
    assert search.dtype == rate.dtype == grad.dtype == dtype
    assert np.any(search[0] != search[1])
    tols = metrics.Tolerances.load()
    expected = []
    for env, step in enumerate(alpha):
        scores = metrics.check_newton_direction(mjm, source, start[env], KEY, tols, search.dtype.name,
                                                search=search[env], grad=grad[env])
        assert all(score.ok for score in scores), [score.line() for score in scores]
        expected.append(reference(mjm, source, start[env], search[env], step))

    mass = search_mass_derivatives(full_m(model, data), start - data.qacc_smooth, search, alpha)
    equality = ls_equality_derivatives(ctx.Jaref[:, :3], rate[:, :3], data.efc_D[:, :3], alpha[:, None])
    cone = elliptic_derivatives(model, data, start, search, alpha)
    rows = [np.column_stack((eq, contact)) for eq, contact in zip(equality, cone, strict=True)]
    total = linesearch_derivative_sum(*mass, *rows, data.efc_active[:, :4])
    reference_parts = np.stack(expected)
    for order in range(2):
        target = reference_parts[:, :, order]
        assert mass[order].dtype == equality[order].dtype == cone[order].dtype == dtype
        parts = np.column_stack((mass[order], equality[order].sum(axis=1), cone[order]))
        testing.assert_fields({'solver_cost': parts}, {'solver_cost': target}, KEY, dtype=dtype)
        combined = {'solver_cost': target.sum(axis=1)}
        testing.assert_fields({'solver_cost': total[order]}, combined, KEY, dtype=dtype)
        for contribution in parts.T:
            with pytest.raises(AssertionError, match='solver_cost:'):
                testing.assert_fields({'solver_cost': total[order] - contribution}, combined, KEY, dtype=dtype)
