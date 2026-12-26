"""Replay the recorded search; the kernel never evaluates a search point."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.core.solver_common.reference import init_context
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch import test_newton_accepted_improvement_stop as replay
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def check(model, operands, expected, compiled, folder, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_continue as _newton_continue
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    count = len(expected)
    group = (count + 127) // 128
    kernel = _newton_continue.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * group) % count
    args = tuple(value[lanes].reshape(shape) for value, shape in zip(operands, kernel.shapes, strict=True))
    if compiled:
        actual, _, _ = compile_program(kernel, args, folder)
    else:
        with _testing.simulator_only():
            actual = kernel.simulate_batch(*args)
    assert actual.dtype == np.int32 and actual.shape == args[0].shape
    checked = metrics.check_array('continue_next', actual.ravel()[:count], expected, 0, 0, np.float32, exact_int=True)
    assert checked.ok and checked.n == count, checked.line()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('compiled', [False, True], ids=['nki', 'trn2'])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_accepted_not_last(count, compiled, tmp_path, monkeypatch):
    start = np.full(count, 15 / 32, np.float32)
    model, data, _ = scalar_problem(start, start, np.float32, iterations=4, tolerance=3 / 32)
    data = data.replace(efc_D=np.full_like(data.efc_D, 32))
    ctx = init_context(model, data, data.qacc_smooth)
    moving = np.random.default_rng(106).permutation(np.arange(count) % 2 == 0)
    ctx = replace(ctx, search=-moving.astype(np.float32)[:, None])
    endpoint, alpha, delta, trace = replay.observe((model, data, ctx), monkeypatch)
    expected = replay.another_round(model, data, endpoint, 1, (alpha, delta))
    wrong = replay.another_round(model, data, endpoint, 1, (alpha, trace[-1].cost))
    np.testing.assert_array_equal(expected, moving)
    assert not np.any(wrong) and np.all(trace[-1].alpha[moving] != alpha[moving])
    grad = (endpoint.Ma - data.qfrc_smooth - endpoint.qfrc_constraint)[:, 0]
    assert np.all(np.abs(endpoint.Jaref * data.efc_D) >= data.efc_frictionloss) and np.all(data.M == 1)
    operands = (alpha, delta, np.ones_like(alpha), abs(grad), 0.5 * grad**2, np.ones(count, np.int32))
    check(model, operands, expected, compiled, tmp_path, monkeypatch)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('compiled', [False, True], ids=['nki', 'trn2'])
def test_only_cost_source_changes(compiled, tmp_path, monkeypatch):
    model, data, ctx = replay.friction_case(np.float32)
    endpoint, alpha, delta, trace = replay.observe((model, data, ctx), monkeypatch)
    changes = (delta, trace[-1].cost)
    expected = np.concatenate([replay.another_round(model, data, endpoint, 1, (alpha, change)) for change in changes])
    np.testing.assert_array_equal(expected, [True, False])
    operands = (alpha.repeat(2), np.concatenate(changes), np.ones(2, np.float32), np.full(2, 0.5, np.float32),
                np.full(2, 0.125, np.float32), np.ones(2, np.int32))
    check(model, operands, expected, compiled, tmp_path, monkeypatch)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('compiled', [False, True], ids=['nki', 'trn2'])
def test_independent_gates(compiled, tmp_path, monkeypatch):
    tol = 0.125
    model = SimpleNamespace(opt=SimpleNamespace(tolerance=tol))
    alpha, delta, scale, gradient, decrement = np.array([
        [-1, -tol / 2, 2, tol, tol],
        [1, -tol / 2, 1, 1, 1],
        [1, -1, 1, tol / 2, 1],
        [1, -1, 1, 1, tol / 2],
        [1, -1, 1, 1, 1],
        [-0., 0, 1, 1, 1],
        [1, 0, 1, 1, 1],
    ], np.float32).T
    remaining = np.array([1, 1, 1, 1, 0, 1, 1], np.int32)
    expected = np.array([1, 0, 0, 0, 0, 0, 1], np.int32)
    check(model, (alpha, delta, scale, gradient, decrement, remaining), expected, compiled, tmp_path, monkeypatch)
