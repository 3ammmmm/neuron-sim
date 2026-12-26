from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import make_data_class
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.support.cases.finite_budget_ports import EvaluationTrace, pack_budget_ports
from tests.solver.linesearch.test_solver_linesearch import KEY, launch
from tests.solver.core.test_solver_common import run_wrapper
from tests.solver.linesearch.test_linesearch_batch import capture
from tests.solver.linesearch.test_newton_linesearch_budget import problem
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


@pytest.fixture(params=[pytest.param('simulator', marks=pytest.mark.simulator),
                        pytest.param('compiled', marks=pytest.mark.compiled)])
def level(request):
    return request.param


def compare(level, got, want):
    from tests.support import kernel_contract_checks as _testing
    if level == 'compiled':
        _testing.assert_kernel_fields(KEY, '*', got, want)
    else:
        testing.assert_fields(got, want, KEY, dtype=np.float32)


def check(inputs, level, folder, indices):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel
    model, data, ctx = inputs
    histories, (refreshed, alpha, delta) = capture(inputs)
    moving = np.flatnonzero(np.any(ctx.search, axis=1))
    traces = [EvaluationTrace(histories[env], 0, len(histories[env]) - 1) for env in moving]
    ports = pack_budget_ports(traces, np.asarray(indices)[moving], max(2, model.opt.ls_iterations))
    rows = np.arange(len(moving)), ports.source_index
    np.testing.assert_array_equal(ports.trial_alpha[rows], alpha[moving])
    np.testing.assert_array_equal(ports.trial_cost[rows], delta[moving])
    group = (data.nenv + 127) // 128
    actual = launch(*inputs, level, folder / 'public', group)
    wrapper = kernel._build(model, group, diagnostics=True)
    values = {key: getattr(ctx, key) if hasattr(ctx, key) else getattr(data, key) for key in wrapper.reads}
    values.update({key: np.zeros_like(ctx.cost) for key in ('alpha', 'improvement', 'neval', 'source_index')})
    packed = make_data_class(values)(nenv=data.nenv, dtype=data.dtype, **values)
    observed = run_wrapper(wrapper, packed, level, folder / 'observed')
    for key in kernel.BINDING.writes:
        np.testing.assert_array_equal(getattr(observed, key), getattr(actual, key), strict=True)
    np.testing.assert_array_equal(observed.neval, [len(history) for history in histories])
    np.testing.assert_array_equal(observed.source_index, indices)
    got = dict(ls_step=actual.alpha, ls_improvement=actual.improvement, qacc=actual.qacc,
               qfrc_constraint=actual.Ma, Jaref=actual.Jaref)
    want = dict(ls_step=alpha, ls_improvement=-delta, qacc=refreshed.qacc,
                qfrc_constraint=refreshed.Ma, Jaref=refreshed.Jaref)
    compare(level, got, want)
    return observed


@pytest.mark.parametrize('budget,equality', [(2, False), (3, False), (4, False), (2, True), (3, True)])
def test_linesearch_trace(budget, equality, level, tmp_path):
    (_, _, original), mjm, source, _, _ = problem(budget, equality)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    ctx = replace(init_context(model, data, data.qacc_smooth), search=original.search.astype(np.float32))
    if equality:
        index, count = 1, 2
    else:
        witness = accepted_budget_witness(budget)
        index = witness.evaluations.index(witness.accepted)
        count = len(witness.evaluations)
    actual = check((model, data, ctx), level, tmp_path, [index])
    assert actual.neval.item() == count
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    compare(level, {'qacc': actual.qacc[0]}, {'qacc': solved.qacc.astype(np.float32)})
    if index:
        assert solved.solver[0].neval == count
        compare(level, {'ls_improvement': actual.improvement},
                {'ls_improvement': np.array([solved.solver[0].improvement], dtype=np.float32)})
    if budget == 4:
        assert actual.alpha.item() != 0 and 0 < actual.source_index.item() < count - 1
    if not index:
        assert actual.alpha.item() == actual.improvement.item() == 0


@pytest.mark.parametrize('count', [7, 129])
def test_linesearch_batch(count, level, tmp_path):
    targets = np.resize([1.984375, 0.8125] if count == 7 else [0.8125, 1.984375], count)
    model, data, ctx = scalar_problem([-3] * count, targets, np.float32, iterations=4, tolerance=0.02)
    direction = ctx.search.copy()
    direction[2] = 0
    indices = np.where(targets > 1, 2, 3)
    indices[2] = 0
    actual = check((model, data, replace(ctx, search=direction)), level, tmp_path, indices)
    np.testing.assert_array_equal(actual.neval, np.where(indices, indices + 1, 0))
    endpoint = np.where(targets > 1, targets - 1, targets / 2)
    endpoint[2] = -3
    np.testing.assert_array_equal(actual.qacc[:, 0], endpoint)
