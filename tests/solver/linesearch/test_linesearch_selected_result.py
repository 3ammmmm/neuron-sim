from dataclasses import replace

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.solver_linesearch import reference as numpy_ref
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_linesearch_batch import capture
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def capture_endpoints(model, data, ctx):
    histories, _ = capture((model, data, ctx))
    points = np.zeros((len(histories), 2, 2), model.dtype)
    for env, rows in enumerate(histories):
        if ctx.search[env].any():
            assert len(rows) == 2
            points[env] = rows[:, :2]
        else:
            assert not len(rows)
    ordered = np.take_along_axis(points, np.argsort(points[:, :, 0])[:, :, None], axis=1)
    return tuple(ordered.reshape(len(points), 4).T), points[:, 1, 0]


def launch(model, operands, level, folder):
    from neuron_sim.solver.linesearch import linesearch_selected_result as selection
    from tests.support import kernel_contract_checks as _testing

    count = len(operands[0])
    group = (count + 127) // 128
    kernel = selection.build(model, group)
    lanes = np.zeros(128 * group, dtype=int)
    lanes[:count] = np.arange(count)
    args = tuple(value[lanes].reshape(shape) for value, shape in zip(operands, kernel.shapes, strict=True))
    if level == 1:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, _ = compile_program(kernel, args, folder)
    assert all(out.shape == args[0].shape for out in outputs)
    return tuple(out.reshape(-1)[:count] for out in outputs)


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_linesearch_replay(count, level, tmp_path):
    lanes = np.arange(count) % 5
    start, smooth, direction = (np.asarray(values, dtype=np.float32)[lanes] for values in
                                ([4095.5, 1, 4, -3, 4], [8192, 2, 2, 2, 2], [1, 1, 1, 2, 0]))
    model, data, ctx = scalar_problem(start, smooth, np.float32, iterations=1, equality=True)
    ctx = replace(ctx, search=direction[:, None])
    operands, last_probe = capture_endpoints(model, data, ctx)
    refreshed, alpha, delta = numpy_ref.linesearch_result(model, data, ctx)
    assert last_probe[0] == alpha[0]
    assert refreshed.cost[0] == ctx.cost[0] and delta[0] == -0.25
    if count > 1:
        assert np.any(operands[1] < operands[3]) and np.any(operands[1] > operands[3])
        assert np.any(delta == 0)
    accepted, step, cost = launch(model, operands, level, tmp_path)
    np.testing.assert_array_equal(accepted, (delta < 0).astype(np.int32), strict=True)
    np.testing.assert_array_equal(step, alpha, strict=True)
    np.testing.assert_array_equal(cost, delta, strict=True)
    assert_fields({'qacc': ctx.qacc + step[:, None] * ctx.search}, {'qacc': refreshed.qacc},
                  'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_distinguishable_ties_and_rejection(level, tmp_path):
    operands = tuple(np.asarray(values, np.float32) for values in
                     ([2, -3, 4], [-1, 0, 2], [5, 6, -7], [-1, 1, 1]))
    accepted, step, cost = launch(None, operands, level, tmp_path)
    np.testing.assert_array_equal(accepted, np.array([1, 0, 0], np.int32), strict=True)
    np.testing.assert_array_equal(step, np.array([5, 0, 0], np.float32), strict=True)
    np.testing.assert_array_equal(cost, np.array([-1, 0, 0], np.float32), strict=True)
