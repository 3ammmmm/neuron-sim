# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_ls_budget_exit_index import witness
from tests.solver.linesearch.test_newton_linesearch_budget import observe, problem
from tests.solver.linesearch.test_solver_linesearch import scalar_problem
from tests.support import fixtures as testing
from tests.support.fixtures import assert_fields


def check_commit(model, data, ctx, alpha, endpoint):
    expected = init_context(model, data, endpoint)
    result = newton_commit_point(model, data, ctx.qacc, ctx.search, alpha)
    assert_fields({'qacc': result.qacc, 'efc_force': result.efc_force},
                  {'qacc': endpoint, 'efc_force': expected.efc_force}, 'solve_newton@training', dtype=endpoint.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_commit(dtype):
    model, data, ctx = scalar_problem([-3, 1, 4], [2, 2, 2], dtype, iterations=1, equality=True)
    ctx = replace(ctx, search=np.array([[2], [1], [0]], dtype=dtype))
    _, alpha, _ = linesearch_result(model, data, ctx)
    np.testing.assert_array_equal(alpha, [2, 0, 0])
    check_commit(model, data.replace(efc_force=ctx.efc_force), ctx, alpha, np.array([[1], [1], [4]], dtype=dtype))


@pytest.mark.parametrize('budget,equality', [(2, False), (3, True), (4, False)],
                         ids=['friction', 'equality', 'interior'])
def test_stale_force_is_not_committed(budget, equality, monkeypatch):
    inputs, _, _, _, _ = problem(budget, equality)
    model, data, ctx = inputs
    trace, selected, _ = observe(inputs, monkeypatch)
    last = trace[0 if equality else -1][2]
    assert selected != last
    endpoint = ctx.qacc + selected * ctx.search
    trial_force = init_context(model, data, ctx.qacc + last * ctx.search).efc_force
    assert np.any(trial_force != init_context(model, data, endpoint).efc_force)
    check_commit(model, data.replace(efc_force=trial_force), ctx, np.array([selected]), endpoint)


def run(kernel, data, level, folder):
    from tests.support import kernel_contract_checks as _testing

    count = len(data[0])
    lanes = np.arange(128 * kernel.G) % count
    args = tuple(np.asarray(values, dtype)[lanes].reshape(shape) for values, dtype, shape in
                 zip(data, kernel.dtypes, kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, _ = compile_program(kernel, args, folder)
    return {name: field.reshape(len(lanes), -1)[:count] for name, field in zip(kernel.writes, result, strict=True)}


def trajectory(budget, equality, public, monkeypatch):
    inputs, _, source, _, row_terms = problem(budget, equality)
    if public:
        trace, alpha, _ = observe(inputs, monkeypatch)
        steps = [value for _, _, value in trace]
        selected, = (index for index, value in enumerate(steps) if value == alpha)
        assert 0 < selected < len(steps) - 1
        solved = None
    else:
        case = witness(budget, equality)
        steps = [point.alpha for point in case.points]
        selected, solved = case.selected, case.solved
        alpha = steps[selected]
    start = inputs[2].qacc.item()
    model, data, ctx = scalar_problem([start], [start], np.float32, budget, equality=equality)
    data = data.replace(efc_D=np.full_like(data.efc_D, source.efc_D.item()))
    direction = inputs[2].search.astype(np.float32)
    expected = newton_commit_point(model, data, ctx.qacc, direction, np.array([alpha], np.float32))
    qacc = np.float32(start) + np.asarray(steps, np.float32) * direction.item()
    force = [-row_terms(value)[1] for value in qacc]
    return selected, qacc, force, expected, solved


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_commit_replay(count, level, monkeypatch, tmp_path):
    from neuron_sim.solver.newton.newton_commit_point import kernel as commit

    cases = [trajectory(budget, equality, public, monkeypatch) for budget, equality, public in
             ((4, False, True), (2, False, False), (3, True, False), (3, False, False))]
    assert cases[1][0] == 0 and cases[3][0] == len(cases[3][1]) - 1
    order = np.random.default_rng(198).permutation(np.arange(count) % len(cases))
    batch = [cases[index] for index in order]
    capacity = max(len(case[1]) for case in cases)
    model = scalar_problem([0], [0], np.float32, capacity, equality=True)[0]
    kernel = commit.build(model, (count + 127) // 128)
    banks = [[np.pad(case[field], (0, capacity - len(case[field])), mode='edge') for case in batch] for field in (1, 2)]
    got = run(kernel, ([case[0] for case in batch], *banks), level, tmp_path)
    want = {name: np.concatenate([getattr(case[3], name) for case in batch]) for name in kernel.writes}
    testing.assert_fields(got, want, 'solve_newton@training', dtype=np.float32)
    for lane, case in enumerate(batch):
        if case[4] is not None:
            testing.assert_fields({name: got[name][lane] for name in kernel.writes},
                                  {name: getattr(case[4], name) for name in kernel.writes},
                                  'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_runtime_vectors(level, tmp_path):
    from neuron_sim.solver.newton.newton_commit_point import kernel as commit

    model = loader.put_model(testing.model('arm'))
    kernel = commit.build(model, 2)
    capacity = model.opt.ls_iterations
    rng = np.random.default_rng(87)
    selected = rng.integers(capacity, size=129)
    banks = [rng.normal(size=(129, capacity, shape[2] // capacity)).astype(np.float32) for shape in kernel.shapes[1:]]
    got = run(kernel, (selected, *banks), level, tmp_path)
    for name, bank in zip(kernel.writes, banks, strict=True):
        np.testing.assert_array_equal(got[name], bank[np.arange(129), selected])


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.newton.newton_commit_point import kernel as commit
    from tests.support import kernel_contract_checks as _testing

    segment = commit.BINDING.segment
    assert _testing.check_compiles(segment, 'arm') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'arm', group) > 0
