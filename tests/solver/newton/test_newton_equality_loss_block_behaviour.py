"""Newton direction after a finite-budget search with equality and friction loss."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_loss_block import equality_loss_block
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.newton.test_newton_mixed_row_state import constraint_at
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_2 import _search

KEY = 'solve_newton@training'
QUADRATIC = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC


def _problem(load, offset, budget):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="Newton" gravity="0 0 0" jacobian="dense" iterations="1" ls_iterations="{budget}">
        <flag warmstart="disable" island="disable"/>
      </option>
      <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><body><joint type="slide"/><geom/><body><geom/>
        <joint type="slide" name="inner" frictionloss="1" solimpfriction=".9 .9 .001"/>
      </body></body></worldbody>
      <equality><joint joint1="inner" solimp=".5 .5 .001" solref="-1000 -1"/></equality>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = load
    source.qpos[1] = offset
    source, = testing.staged(mjm, [source], 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    assert mass[0, 1] != 0 and source.ne == source.nf == 1
    jac = source.efc_J.reshape(2, mjm.nv)
    assert np.any(jac[0] * jac[1])
    return mjm, source, mass, jac


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('load,offset,budget,adopted,branches', [
    pytest.param(.625, 0, 2, 0, (False, False, False), id='reject'),
    pytest.param(.625, 0, 3, 2, (False, True, True), id='enter'),
    pytest.param(.625, 0, 4, 2, (False, True, False), id='discard-midpoint'),
    pytest.param(1., 0, 3, 2, (False, False, False), id='stay-linear'),
    pytest.param(.125, 0, 2, 1, (True, True, True), id='stay-quadratic'),
    pytest.param(.125, -.01, 2, 1, (True, False, False), id='leave'),
])
def test_accepted_mixed_direction(dtype, load, offset, budget, adopted, branches, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, source, mass, jac = _problem(load, offset, budget)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    slots = np.flatnonzero(data.efc_active[0])
    np.testing.assert_array_equal(data.efc_type[0, slots], source.efc_type)
    equality, friction = (weight * np.outer(row, row) for weight, row in zip(source.efc_D, jac, strict=True))

    def reference(qacc):
        jar, state, force = constraint_at(mjm, source, qacc)
        assert state[0] == QUADRATIC
        quadratic = state[1] == QUADRATIC
        block = mass + equality + quadratic * friction
        grad = mass @ qacc - source.qfrc_smooth - jac.T @ force
        return quadratic, jar, block, grad

    start = data.qacc_smooth[0]
    initial, _, base, grad0 = reference(start)
    search = np.linalg.solve(base, -grad0).astype(dtype)
    witness = _search(mjm, source, start, search, budget, monkeypatch)
    accepted, last = witness.accepted, witness.last_trial
    assert accepted is witness.evaluations[adopted]
    assert (accepted.probe.alpha == 0) == (adopted == 0)
    assert witness.delta_cost < 0 if adopted else last.cost > accepted.cost
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    alpha = np.array([accepted.probe.alpha], dtype=dtype)
    commit = newton_commit_point(model, data, start[None], search[None], alpha)
    np.testing.assert_array_equal(commit.qacc[0], accepted.qacc)
    testing.assert_fields(dict(qacc=commit.qacc[0], efc_force=commit.efc_force[0, slots]),
                          dict(qacc=solved.qacc, efc_force=solved.efc_force), KEY, dtype=dtype)
    trial, _, _, _ = reference(last.qacc)
    current, jar, expected, grad = reference(accepted.qacc)
    assert (initial, current, trial) == branches
    residual = init_context(model, data, commit.qacc).Jaref[:, slots]
    level = np.dtype(dtype).name
    updates = metrics.check_line_update(mjm, source, start, search, alpha.item(), qacc=commit.qacc[0],
                                        Jaref=residual[0], level=level)
    assert all(result.ok for result in updates), [result.line() for result in updates]
    testing.assert_fields(dict(efc_force=commit.efc_force[0, slots], Jaref=residual[0]),
                          dict(efc_force=accepted.efc_force, Jaref=jar), KEY, dtype=dtype)
    gradient = newton_generalized_gradient(model, data, commit.qacc, commit.efc_force).grad
    block = equality_loss_block(model, data, residual[:, 1:])
    direction = newton_direction(block, gradient)
    assert gradient.dtype == block.dtype == direction.dtype == dtype
    np.testing.assert_array_equal(block[0], expected.astype(dtype))

    tols = metrics.Tolerances.load()

    def score(search, grad=None):
        return metrics.check_newton_direction(mjm, source, accepted.qacc, KEY, tols, level, search=search, grad=grad)

    for candidate, gradient_at_point in ((direction[0], gradient[0]), (np.linalg.solve(expected, -grad), grad)):
        results = score(candidate, gradient_at_point)
        assert len(results) == 2 and all(result.ok for result in results), [result.line() for result in results]

    if not initial and not current:
        missing, = score(newton_direction(block - equality.astype(dtype), gradient)[0])
        assert not missing.ok
    if current != trial:
        trial_jar = init_context(model, data, last.qacc[None]).Jaref[:, slots[1:]]
        stale = equality_loss_block(model, data, trial_jar)
        wrong, = score(newton_direction(stale, gradient)[0])
        assert not wrong.ok
