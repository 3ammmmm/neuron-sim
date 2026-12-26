"""Replay one accepted Newton step with a connect constraint and an elliptic contact."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_eq_cone_block.reference import eq_cone_block
from neuron_sim.solver.newton_directions.newton_eq_cone_direction.reference import eq_cone_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic
from neuron_sim.solver.newton.newton_next_row_residual.reference import newton_next_row_residual
from neuron_sim.solver.core.solver_common.reference import init_context, update_constraint
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_2 import _search
from tests.primitives.test_chol import check_residual
from tests.solver.newton.test_newton_eq_cone_block import reference_blocks

KEY = 'solve_newton@training'
CONE = mujoco.mjtConstraintState.mjCNSTRSTATE_CONE
QUADRATIC = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
FREE = mujoco.mjtConstraintState.mjCNSTRSTATE_SATISFIED


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('normal, offset, before, after', [
    (1, 2, CONE, QUADRATIC), (1, -8, CONE, FREE), (6, 2, FREE, CONE), (1, -2, CONE, CONE),
], ids=['stick', 'release', 'engage', 'slide'])
def test_refresh_contact(dtype, normal, offset, before, after, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="elliptic" solver="Newton" impratio="1" ls_iterations="3"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .125"/>
        <body name="ball" pos="0 0 .15625"><freejoint/>
          <geom name="sphere" pos="0 0 -.0625" size=".125" mass="1"/></body>
      </worldbody><contact><pair geom1="floor" geom2="sphere" condim="3" friction="1 2 .01 .01 .01"/></contact>
      <equality><connect body1="ball" anchor="0 0 .25"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert (source.ncon, source.contact.efc_address[0], source.nefc) == (1, 3, 6)
    source.qacc[:] = 0
    source.efc_aref[:] = -np.array([.25, -.5, offset, normal, 3, -2])
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    raw = data.M.copy(), data.efc_J.copy(), data.efc_D.copy()
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    equality = jac[:3].T @ np.diag(source.efc_D[:3]) @ jac[:3]
    level = np.dtype(dtype).name
    tols = metrics.Tolerances.load()

    def score(qacc, search, grad=None):
        return metrics.check_newton_direction(mjm, source, qacc, KEY, tols, level, search=search, grad=grad)

    def check_round(ctx, force, state):
        qacc = ctx.qacc[0]
        jar = jac @ qacc - source.efc_aref
        mujoco.mj_constraintUpdate(mjm, source, jar, None)
        np.testing.assert_array_equal(source.efc_state[:3], QUADRATIC)
        np.testing.assert_array_equal(source.efc_state[3:], state)
        np.testing.assert_array_equal(ctx.active[0], source.efc_state == QUADRATIC)
        testing.assert_fields({'efc_force': ctx.efc_force[0]}, {'efc_force': source.efc_force}, KEY, dtype=dtype)
        if state == CONE:
            _, _, contact = reference_blocks(mjm, source, jar)
        elif state == QUADRATIC:
            contact = jac[3:].T @ np.diag(source.efc_D[3:]) @ jac[3:]
        else:
            contact = np.zeros_like(mass)
        expected = mass + equality + contact
        block = eq_cone_block(model, data, ctx)
        testing.assert_fields({'M': block[0]}, {'M': expected}, 'crb', dtype=dtype)
        grad = newton_generalized_gradient(model, data, ctx.qacc, force).grad
        search, rate = eq_cone_direction(model, data, ctx, grad)
        assert block.dtype == grad.dtype == search.dtype == rate.dtype == dtype
        results = score(qacc, search[0], grad[0])
        assert all(result.ok for result in results), [result.line() for result in results]
        check_residual(expected[None], search[..., None], -grad[..., None], level)
        return contact, block, grad, search, rate

    base = init_context(model, data, data.qacc)
    old_contact, old_block, _, first, rate = check_round(base, base.efc_force, before)
    witness = _search(mjm, source, data.qacc[0], first[0], mjm.opt.ls_iterations, monkeypatch)
    assert witness.delta_cost < 0 and witness.accepted is not witness.start
    trials = np.array([[entry.probe.alpha for entry in witness.evaluations]], dtype=dtype)
    index, = (idx for idx, entry in enumerate(witness.evaluations) if entry is witness.accepted)
    alpha = np.array([witness.accepted.probe.alpha], dtype=dtype)
    point = newton_commit_point(model, data, data.qacc, first, alpha)
    np.testing.assert_array_equal(point.qacc[0], witness.accepted.qacc)
    testing.assert_fields({'efc_force': point.efc_force[0]}, {'efc_force': witness.accepted.efc_force},
                          KEY, dtype=dtype)
    jar = newton_next_row_residual(base.Jaref, rate, trials, np.array([index]), data.efc_active)
    current = update_constraint(model, data, replace(init_context(model, data, point.qacc), Jaref=jar))
    results = metrics.check_line_search(mjm, source, data.qacc[0], first[0], alpha[0],
                                        -witness.accepted.probe.delta, KEY, tols, level)
    results += metrics.check_line_update(mjm, source, data.qacc[0], first[0], alpha[0],
                                         qacc=point.qacc[0], Ma=current.Ma[0], Jaref=jar[0], level=level)
    assert all(result.ok for result in results), [result.line() for result in results]
    contact, _, grad, _, _ = check_round(current, point.efc_force, after)
    assert mass[0, 4] != 0 and equality[0, 4] != 0 and old_contact[0, 4] != contact[0, 4]
    for wrong in (old_block, mass_elliptic(model, data, current)):
        rejected, = score(point.qacc[0], newton_direction(wrong, grad)[0])
        assert rejected.field == 'newton:search' and not rejected.ok, rejected.line()
    for field, original in zip((data.M, data.efc_J, data.efc_D), raw, strict=True):
        np.testing.assert_array_equal(field, original)
