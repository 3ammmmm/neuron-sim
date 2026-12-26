# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c, src/engine/engine_solver.c (MuJoCo 4.1.0).
"""MuJoCo 4.1.0 engine_core_constraint.c and engine_solver.c: one shared-DOF Newton direction."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.newton.test_newton_mixed_row_state import constraint_at
from tests.primitives.test_chol import _assert_close, check_residual

KEY = 'solve_newton@training'
STATE = mujoco.mjtConstraintState
QUAD = STATE.mjCNSTRSTATE_QUADRATIC
POINTS = [
    ((1, 1, 3, 2), QUAD),
    ((1, 1, -3, 2), QUAD),
    ((-1, 6, 2, 0), STATE.mjCNSTRSTATE_LINEARPOS),
    ((2, -5, -4, 3), STATE.mjCNSTRSTATE_LINEARNEG),
    ((-2, 0, 1, -1), QUAD),
]


def problem():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="Newton" cone="elliptic" jacobian="dense" gravity="0 0 0"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
        <body><joint type="slide" axis="1 0 0"/>
          <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
          <body pos="0 0 .0625">
            <joint type="slide" axis="1 0 0" frictionloss="2" solimpfriction=".5 .5 .001"/>
            <joint type="slide" axis="0 1 0"/><joint type="slide"/>
            <geom name="ball" size=".125" mass="1"/>
          </body>
        </body>
      </worldbody>
      <contact><pair geom1="floor" geom2="ball" friction="1 2 .01 .01 .01"
                     solimp=".5 .5 .001" solref="-8 -1"/></contact>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = [2, -3, 1, 4]
    mujoco.mj_forward(mjm, source)
    assert (source.nf, source.ncon, source.nefc, source.contact[0].efc_address) == (1, 1, 4, 1)
    assert source.contact[0].mu == 1
    return mjm, source


def reference(mjm, source, point, branch):
    jar, states, force = constraint_at(mjm, source, point)
    np.testing.assert_array_equal(states, [branch] + [STATE.mjCNSTRSTATE_CONE] * 3)
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    jac = source.efc_J.reshape(4, mjm.nv)
    assert mass[0, 1] != 0 and jac[0, 1] * jac[3, 1] != 0
    grad = mass @ point - source.qfrc_smooth - jac.T @ force
    loss = (states[0] == QUAD) * source.efc_D[0] * np.outer(jac[0], jac[0])

    friction = source.contact[0].friction[:2]
    radius = np.linalg.norm(friction * jar[2:])
    slope = friction**2 * jar[2:] / radius
    gap = np.r_[-1., slope]
    cone = np.outer(gap, gap)
    cone[1:, 1:] += (1 - jar[1] / radius) * (np.diag(friction**2) - np.outer(slope, slope))
    cone *= source.efc_D[1] / 2
    assert cone[1, 2] != 0
    system = mass + loss + jac[1:].T @ cone @ jac[1:]
    uncoupled = cone.copy()
    uncoupled[1, 2] = uncoupled[2, 1] = 0
    omissions = {'tangent coupling': mass + loss + jac[1:].T @ uncoupled @ jac[1:]}
    if branch == QUAD:
        omissions['friction curvature'] = system - loss
    return grad, system, omissions


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('indices', [(0,), (1,), (2,), (3,), (4,), (2, 0, 3, 1, 4)],
                         ids=['tangent-pos', 'tangent-neg', 'linear-pos', 'linear-neg', 'zero-loss-jar', 'mixed'])
def test_friction_cone_direction(dtype, indices, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, source = problem()
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * len(indices), model, dtype)
    qacc = np.array([POINTS[index][0] for index in indices], dtype=dtype)
    ctx = init_context(model, data, qacc)
    grad = newton_generalized_gradient(model, data, qacc, ctx.efc_force).grad
    loss = friction_curvature(data.efc_J[:, 0], data.efc_D[:, 0], data.efc_frictionloss[:, 0], ctx.Jaref[:, 0])
    system = mass_elliptic(model, data, ctx) + loss
    search = newton_direction(system, grad)
    assert system.dtype == grad.dtype == search.dtype == dtype
    assert grad.shape == search.shape == qacc.shape
    assert np.all((search * grad).sum(axis=1) < 0)
    level = qacc.dtype.name
    check_residual(system, search[..., None], -grad[..., None], level)
    tols = metrics.Tolerances.load()
    for env, index in enumerate(indices):
        point = qacc[env]
        expected_grad, hessian, omissions = reference(mjm, source, point, POINTS[index][1])
        expected = np.linalg.solve(hessian, -expected_grad)
        if dtype == np.float64:
            _assert_close(grad[env], expected_grad)
            _assert_close(system[env], hessian)
            _assert_close(search[env], expected)
        scores = metrics.check_newton_direction(mjm, source, point, KEY, tols, level,
                                                search=search[env], grad=grad[env])
        assert all(score.ok for score in scores), [score.line() for score in scores]
        for missing, incomplete in omissions.items():
            wrong = np.linalg.solve(incomplete, -expected_grad)
            score, = metrics.check_newton_direction(mjm, source, point, KEY, tols, level, search=wrong)
            assert not score.ok, f'Environment {env} still passes without {missing}'
