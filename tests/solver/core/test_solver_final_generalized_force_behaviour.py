# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c, src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: check second Newton writeback; isolate unilateral rows.
"""Check the second Newton writeback independently of the last evaluated trial."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.solver_linesearch import reference as search
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from neuron_sim.types import ConstraintType
from tests.solver.linesearch.test_humanoid_newton_row_rate import first_round as first_round
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_2 import SOLVE
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import system as system


def _check(actual, expected):
    testing.assert_fields(actual, expected, SOLVE, 'humanoid', next(iter(expected.values())).dtype)


@pytest.fixture
def second(system, first_round, budget, monkeypatch, record_property):
    from tests.support.mujoco_reference import solver32

    rows, _, slots, _ = first_round
    hessian, grad, _, _, _, _, (mjm, source, start, _) = system
    direction = newton_direction(hessian, grad)
    dtype = start.dtype
    mjm.opt.iterations = 2
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    assert solved.solver_niter[0] == 2 and solved.solver[0].neval == budget
    problem = solver32.Problem(mjm, source, dtype)
    line = solver32.Line(problem, start, problem.M @ start, problem.J @ start - problem.aref, direction[0])
    evaluate = line.eval
    evaluations = []

    def sample(step):
        values = evaluate(step)
        evaluations.append((step, values[0]))
        return values

    monkeypatch.setattr(line, 'eval', sample)
    alpha, improvement, _ = solver32.line_search(line, mjm.opt.tolerance * mjm.opt.ls_tolerance, budget, problem.scale)
    assert 2 <= len(evaluations) == line.neval <= budget and alpha > 0 and improvement > 0
    adopted, = (index for index, point in enumerate(evaluations) if point == (alpha, -improvement))
    record_property('second_index', adopted)
    qacc = start + alpha * direction[0]
    assert np.any(qacc != start)
    record_property('second_alpha', float(alpha))
    testing.assert_fields({'qacc': qacc}, {'qacc': solved.qacc}, SOLVE, 'humanoid', dtype)

    kind = rows.efc_type[0, slots]
    limit = kind == ConstraintType.LIMIT_JOINT
    contact = kind == ConstraintType.CONTACT_PYRAMIDAL
    assert limit.any() and contact.any() and (limit | contact).all()
    jac = rows.efc_J[0, slots]

    def reference(acc):
        residual = jac @ acc - rows.efc_aref[0, slots]
        force = -rows.efc_D[0, slots] * np.minimum(residual, 0)
        generalized = jac.T @ force
        assert alpha.dtype == direction.dtype == acc.dtype == dtype
        assert residual.dtype == force.dtype == generalized.dtype == dtype
        return dict(qacc=acc, Jaref=residual, efc_force=force, qfrc_constraint=generalized)

    model = loader.put_model(mjm).cast(dtype)
    model = replace(model, opt=replace(model.opt, ls_iterations=1))
    first = init_context(model, rows, start[None])
    trials = []
    prepare = search._prepare

    def trace(model, rows, ctx, mv, jv):
        evaluate, gauss = prepare(model, rows, ctx, mv, jv)

        def observe(step):
            point = evaluate(step)
            trials.append(point)
            return point

        return observe, gauss

    monkeypatch.setattr(search, '_prepare', trace)
    refreshed, step, delta = search.linesearch_result(model, rows, replace(first, search=direction))
    assert len(trials) == 2 and step.item() > 0 and delta.item() < 0
    assert any(point.alpha == step and point.cost == delta for point in trials)
    assert trials[-1].alpha == step
    numpy_ref = reference(start + step[0] * direction[0])
    expected = reference(qacc)
    _check(numpy_ref, expected)
    last = init_context(model, rows, start[None] + trials[1].alpha[:, None] * direction / 2)
    committed = newton_commit_point(model, rows.replace(efc_force=last.efc_force), start[None], direction, alpha[None])

    def writeback(values):
        result = final_generalized_force(values, rows.efc_active, rows.efc_J)
        assert values.dtype == result.dtype == dtype
        return dict(efc_force=values[0, slots], qfrc_constraint=result[0])

    actual = dict(qacc=committed.qacc[0], **writeback(committed.efc_force))
    context = dict(qacc=refreshed.qacc[0], Jaref=refreshed.Jaref[0, slots], efc_force=refreshed.efc_force[0, slots],
                   qfrc_constraint=refreshed.qfrc_constraint[0])
    _check(context, numpy_ref)
    return expected, actual, {'first': writeback(first.efc_force), 'last': writeback(last.efc_force)}


@pytest.mark.parametrize('budget', [3, 4])
def test_second_writeback(second):
    expected, actual, _ = second
    _check(actual, {field: expected[field] for field in actual})
    assert np.any(expected['efc_force'] > 0)


@pytest.mark.parametrize('budget', [3])
@pytest.mark.parametrize('stale', ['first', 'last'])
def test_reject_stale_force(second, stale):
    expected, _, wrong = second
    for field in wrong[stale]:
        with pytest.raises(AssertionError, match=f'{field}:'):
            _check({field: wrong[stale][field]}, {field: expected[field]})
