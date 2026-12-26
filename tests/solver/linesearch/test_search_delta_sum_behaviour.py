"""Score fixed Newton trials against independent MuJoCo endpoint costs."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.linesearch.equality_search_delta import equality_search_delta
from neuron_sim.solver.newton_directions.newton_eq_cone_direction.reference import eq_cone_direction
from neuron_sim.solver.linesearch.search_delta_sum import search_delta_sum
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.solver.linesearch.solver_linesearch.reference import _prepare
from neuron_sim.primitives.support.reference import full_m, mul_m
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from tests.solver.newton.test_newton_mass_base import product
from tests.solver.linesearch.test_search_row_slope import jac_vec

KEY = 'solve_newton@training'
CONE = mujoco.mjtConstraintState.mjCNSTRSTATE_CONE
BOTTOM = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC


def endpoint(mjm, source, qacc):
    offset = qacc - source.qacc_smooth
    mass = 0.5 * offset @ product(mjm, source, offset)
    residual = jac_vec(mjm, source, qacc) - source.efc_aref
    equality = 0.5 * source.efc_D[:3] * residual[:3]**2
    cone = np.empty(1)
    mujoco.mj_constraintUpdate(mjm, source, np.r_[np.zeros(3), residual[3:]], cone)
    return np.r_[mass, equality, cone], residual, source.efc_state[3:].copy()


def cone_work(ctx):
    return -0.5 * ctx.Jaref[:, 3:] * ctx.efc_force[:, 3:]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('step,region', [(0., CONE), (.25, CONE), (.5, CONE), (.75, BOTTOM), (1., BOTTOM), (2., CONE)],
                         ids=['zero', 'quarter', 'half', 'enter-bottom', 'unit', 'overshoot'])
def test_mixed_trial(dtype, step, region, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="elliptic" solver="Newton" impratio="1"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .125"/>
        <body name="ball" pos="0 0 .15625"><freejoint/>
          <geom name="sphere" pos="0 0 -.0625" size=".125" mass="1"/></body>
      </worldbody><contact><pair geom1="floor" geom2="sphere" condim="3" friction="1 2 .01 .01 .01"/></contact>
      <equality><connect body1="ball" anchor="0 0 .25"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert (source.ncon, source.ne, source.contact.efc_address[0], source.nefc) == (1, 3, 3, 6)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    assert data.efc_active.all()
    jac = data.efc_J[0]
    assert np.any(jac[:3].any(axis=0) & jac[3:].any(axis=0))
    start = np.array([[256, 128, 32, 0, 0, 0]], dtype=dtype)
    ctx = _solver.init_context(model, data, start)
    grad = ctx.Ma - data.qfrc_smooth - ctx.qfrc_constraint
    direction, rates = eq_cone_direction(model, data, ctx, grad)
    assert direction.dtype == dtype
    results = metrics.check_newton_direction(mjm, source, start[0], KEY, metrics.Tolerances.load(),
                                             np.dtype(dtype).name, search=direction[0], grad=grad[0])
    assert results and all(result.ok for result in results), [result.line() for result in results]
    testing.assert_fields({'Jaref': rates[0]}, {'Jaref': jac_vec(mjm, source, direction[0])}, KEY, dtype=dtype)

    alpha = np.array([step], dtype=dtype)
    mass = search_mass_delta(full_m(model, data), start - data.qacc_smooth, direction, alpha)
    equality = equality_search_delta(ctx.Jaref[:, :3], rates[:, :3], data.efc_D[:, :3], alpha[:, None])
    residual = trial_row_residual(ctx.Jaref, rates, alpha, data.efc_active)
    trial = _solver.update_constraint(model, data, replace(ctx, Jaref=residual))
    cone_rows = cone_work(trial) - cone_work(ctx)
    cone = cone_rows.sum(axis=1)
    rows = np.concatenate((equality, cone_rows), axis=1)
    total = search_delta_sum(mass, rows, data.efc_active)
    evaluate, _ = _prepare(model, data, replace(ctx, search=direction), mul_m(model, data, direction), rates)
    score = evaluate(alpha).cost

    initial = start[0].astype(np.float64)
    before, _, state = endpoint(mjm, source, initial)
    after, expected_residual, end_state = endpoint(mjm, source, initial + step * direction[0].astype(np.float64))
    np.testing.assert_array_equal(state, CONE.value)
    np.testing.assert_array_equal(end_state, region.value)
    np.testing.assert_array_equal(trial.active[0, 3:], region == BOTTOM)
    testing.assert_fields({'Jaref': residual[0]}, {'Jaref': expected_residual}, KEY, dtype=dtype)
    delta = after - before

    def check_cost(actual, expected):
        testing.assert_fields({'solver_cost': actual}, {'solver_cost': expected}, KEY, dtype=dtype)

    check_cost(mass, delta[:1])
    check_cost(equality[0], delta[1:4])
    check_cost(equality.sum(axis=1), [delta[1:4].sum()])
    check_cost(cone, delta[4:])
    check_cost(total, [delta.sum()])
    check_cost(score, [delta.sum()])
    if step == 0:
        for actual in (mass, rows, total, score):
            np.testing.assert_array_equal(actual, 0)
    else:
        assert all(value != 0 for value in (delta[0], delta[1:4].sum(), delta[4]))
    if step == 1:
        other = equality_search_delta(ctx.Jaref[:, :3], rates[:, :3], data.efc_D[:, :3], alpha[:, None] / 4)
        for wrong in (mass + cone, mass + equality.sum(axis=1), mass + other.sum(axis=1) + cone):
            with pytest.raises(AssertionError, match='solver_cost:'):
                check_cost(wrong, [delta.sum()])
