"""Mixed Newton exits against MuJoCo 4.1.0 mj_fwdConstraint, one search per active lane."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_2 import _search
from tests.scenarios.test_newton_search_budget_reset import first_ports


def _frame(mjm, model, dtype, active, depth, previous):
    sources = [mujoco.MjData(mjm) for _ in range(2)]
    for env, source in enumerate(sources):
        if previous is None:
            source.qacc[:] = (31, -32)
            source.qfrc_constraint[:] = (-410, 420)
            source.qacc_warmstart[:] = (51, -52)
        else:
            source.qacc[:] = previous.qacc[env]
            source.qfrc_constraint[:] = previous.qfrc_constraint[env]
            source.qacc_warmstart[:] = previous.qacc[env]
        if env == active:
            source.qpos[:] = (-.8, -depth)
            source.qacc_warmstart[:] = (1.5, 0)
        else:
            source.qpos[:] = 1
            source.qfrc_applied[:] = mjm.body_mass[1] * np.array([3, -2])
    sources = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    if dtype == np.float32:
        from tests.support.mujoco_reference import mjref

        for source in sources:
            mjref.round_data_f32(source)
    data = loader.put_data(mjm, sources, model, dtype)
    if previous is not None:
        data = data.replace(efc_force=previous.efc_force.copy())
    empty = 1 - active
    assert sources[empty].nefc == 0 and sources[active].nefc == 2
    np.testing.assert_array_equal(data.efc_active.sum(axis=1), [source.nefc for source in sources])
    assert data.qfrc_constraint[empty].any()
    for field in (data.qacc, data.qacc_warmstart):
        assert field[empty].any() and not np.array_equal(field[empty], data.qacc_smooth[empty])
    return sources, data


def _exit(model, data, initial, alpha):
    constrained = data.efc_active.any(axis=1)
    start = np.where(constrained[:, None], initial.qacc, data.qacc_smooth)
    point = newton_commit_point(model, data, start, initial.direction, alpha)
    force = final_generalized_force(point.efc_force, data.efc_active, data.efc_J)
    return data.replace(qacc=point.qacc, efc_force=point.efc_force, qfrc_constraint=force)


def _check(mjm, sources, result, tols):
    from tests.support.mujoco_reference import metrics

    for env, source in enumerate(sources):
        mask = result.efc_active[env]
        np.testing.assert_array_equal(result.efc_type[env, mask], source.efc_type)
        np.testing.assert_array_equal(result.efc_id[env, mask], source.efc_id)
        checks = metrics.check_solve(mjm, source, 'solve_newton@training', tols, result.qacc.dtype.name,
                                     qacc=result.qacc[env], efc_force=result.efc_force[env, mask],
                                     qfrc_constraint=result.qfrc_constraint[env])
        for check in checks:
            assert check.ok, f'env {env}: {check.line()}'


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('first', [0, 1], ids=['active-first', 'empty-first'])
@pytest.mark.parametrize('budget,depth', [(2, .25), (2, 1.), (3, .25)], ids=['reject', 'full-step', 'interior'])
def test_mixed_newton_exit(dtype, first, budget, depth, monkeypatch):
    from tests.support.mujoco_reference import metrics

    tols = metrics.Tolerances.load()
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="Newton" iterations="1" ls_iterations="{budget}" gravity="0 0 0">
        <flag island="disable"/>
      </option>
      <default><joint type="slide" range="0 3" solimplimit=".8 .8 .001" solreflimit="-1 -1"/></default>
      <worldbody><body><joint axis="1 0 0"/><joint axis="0 1 0"/><geom mass="1024" size=".1"/></body></worldbody>
    </mujoco>''')
    model = loader.put_model(mjm).cast(dtype)
    previous = None
    trials = np.full((2, budget + 1), np.nan, dtype)
    adopted = np.full(2, -1, np.int32)
    for active, penetration in ((first, depth), (1 - first, 1.25 - depth)):
        sources, data = _frame(mjm, model, dtype, active, penetration, previous)
        initial = newton_initial_limit_direction(model, data)
        witness = _search(mjm, sources[active], initial.qacc[active], initial.direction[active], budget, monkeypatch)
        ports = first_ports(witness, trials.shape[1])
        trials[active] = ports.trial_alpha[0]
        adopted[active] = ports.source_index[0]
        assert ports.done_before[0, adopted[active]] == 0
        assert witness.evaluations[adopted[active]] is witness.accepted
        lanes = np.flatnonzero(data.efc_active.any(axis=1))
        alpha = np.zeros(2, dtype)
        alpha[lanes] = trials[lanes, adopted[lanes]]
        result = _exit(model, data, initial, alpha)
        assert result.qacc.dtype == result.efc_force.dtype == result.qfrc_constraint.dtype == dtype
        _check(mjm, sources, result, tols)

        empty = 1 - active
        stale = result.qfrc_constraint.copy()
        stale[empty] = data.qfrc_constraint[empty]
        with pytest.raises(AssertionError, match=rf'env {empty}: .*qfrc_constraint'):
            _check(mjm, sources, result.replace(qfrc_constraint=stale), tols)
        wrong = alpha.copy()
        if previous is not None:
            wrong[active] = trials[empty, adopted[empty]]
            with pytest.raises(AssertionError, match=rf'env {active}: .*qacc'):
                _check(mjm, sources, _exit(model, data, initial, wrong), tols)
        if budget == 2 and penetration == .25:
            assert witness.accepted is not witness.last_trial
            wrong[active] = witness.last_trial.probe.alpha
            with pytest.raises(AssertionError, match=rf'env {active}: .*qacc'):
                _check(mjm, sources, _exit(model, data, initial, wrong), tols)
        previous = result
