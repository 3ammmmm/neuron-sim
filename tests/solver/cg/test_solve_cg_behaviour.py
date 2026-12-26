"""Compare independent one- and two-round boxstack CG exits in both call orders."""

import copy
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.runtime.test_launcher_behaviour import CG, _before_constraint, metrics, mjref

FIELDS = ('qacc', 'efc_force', 'qfrc_constraint')
KEY = 'solve_cg@training'


def _check_round(mjm, source, before, after, slots, rows, level, tols):
    qacc, search, alpha = before.qacc[0], before.search[0], after.alpha[0]
    start = dict(Ma0=before.Ma[0], Jaref0=before.Jaref[0, slots], rows=rows)
    checks = metrics.check_line_search(mjm, source, qacc, search, alpha, after.improvement[0],
                                       KEY, tols, level, model='boxstack')
    checks += metrics.check_line_update(mjm, source, qacc, search, alpha, level=level, **start,
                                        qacc=after.qacc[0], Ma=after.Ma[0], Jaref=after.Jaref[0, slots])
    checks += metrics.check_cg_direction(mjm, source, qacc, search, before.grad[0], before.Mgrad[0], alpha,
                                         KEY, tols, level, model='boxstack', **start, search=after.search[0],
                                         grad=after.grad[0], Mgrad=after.Mgrad[0])
    assert all(check.ok for check in checks), [check.line() for check in checks if not check.ok]


@pytest.fixture(scope='module', params=[0., -10.], ids=['original', 'loaded'])
def snapshot(request):
    return _before_constraint('training', request.param)


@pytest.fixture(scope='module', params=[np.float32, np.float64], ids=['float32', 'float64'])
def exits(snapshot, request):
    dtype = request.param
    mjm, source = snapshot
    source = copy.copy(source)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
        mjref.round_data_f32(source)
    mjref.scrub(source, CG.scrub)
    source.solver_niter[:] = 0
    models = {}
    for budget in (1, 2):
        ref_model = mjref.with_options(mjm, {'iterations': budget})
        model = loader.put_model(ref_model).cast(dtype)
        assert model.opt.iterations == budget and model.opt.tolerance == 0
        reference = copy.copy(source)
        mujoco.mj_fwdConstraint(ref_model, reference)
        assert reference.solver_niter[0] == budget and not reference.warning.number.any()
        models[budget] = ref_model, model

    slots = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
    rows = np.arange(source.nefc)
    assert rows.size and (slots >= 0).all()
    tols = metrics.Tolerances.load()
    level = np.dtype(dtype).name

    def compare(budget, fields):
        return metrics.check_solve(models[budget][0], source, KEY, tols, level, model='boxstack', rows=rows,
                                   qacc=fields['qacc'][0], efc_force=fields['efc_force'][0, slots],
                                   qfrc_constraint=fields['qfrc_constraint'][0])

    def run(budget):
        ref_model, model = models[budget]
        inputs = loader.put_data(mjm, [source], model, dtype=dtype)
        iteration = solve_cg.iteration

        def checked_iteration(model, data, before):
            after = iteration(model, data, before)
            _check_round(ref_model, source, before, after, slots, rows, level, tols)
            return after

        with patch.object(solve_cg, 'iteration', side_effect=checked_iteration) as observed:
            result = launcher.run_segment(model, inputs, CG.name, device='reference')
        assert observed.call_count == budget
        assert result.solver_niter[0] == budget
        active = result.efc_active[0]
        np.testing.assert_array_equal(np.flatnonzero(active), np.sort(slots))
        np.testing.assert_array_equal(result.efc_force[0, ~active], 0)
        projected = inputs.efc_J[0, active].T @ result.efc_force[0, active]
        assert all(getattr(result, name).dtype == dtype for name in FIELDS)
        fields = {name: getattr(result, name).copy() for name in (*FIELDS, 'efc_active')}
        return fields, projected[None]

    orders = [{budget: run(budget) for budget in order} for order in ((1, 2), (2, 1))]
    return dtype, compare, orders


@pytest.mark.parametrize('budget', [1, 2], ids=['one-round', 'two-round'])
def test_budget_exit(exits, budget):
    dtype, compare, (forward, reverse) = exits
    actual, projected = forward[budget]
    testing.assert_fields(actual, {'qfrc_constraint': projected}, KEY, 'boxstack', dtype)
    other, other_projection = reverse[budget]
    for name, value in actual.items():
        np.testing.assert_array_equal(other[name], value, strict=True, err_msg=name)
    np.testing.assert_array_equal(other_projection, projected, strict=True)
    checks = compare(budget, actual)
    assert all(check.ok for check in checks), [check.line() for check in checks if not check.ok]
    if budget == 2:
        stale = compare(budget, forward[1][0])
        assert any(not check.ok for check in stale if check.field in ('solve:qacc', 'solve:efc_force'))
