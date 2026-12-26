from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.cg_continue import cg_continue
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from neuron_sim.rigid.core.solve_m.reference import solve
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_cg_initial_direction import initial_direction_case
from tests.scenarios.test_cg_stop_fixture import build
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def _check(model, fields, expected_acc, expected_bit, level, tmp_path, mode='validation', model_name='*'):
    from neuron_sim.solver.cg import cg_accept_stop as segment
    from tests.support import kernel_contract_checks as _testing

    count = len(expected_bit)
    group = (count + 127) // 128
    lanes = np.arange(128 * group) % count
    kernel = segment.build(model, group, mode)
    args = tuple(field[lanes].reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True))
    if level == 'trn2':
        outputs, seconds, counts = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    acc, bit = outputs
    assert acc.shape == args[3].shape and bit.shape == args[0].shape
    acc = acc.reshape(len(lanes), model.nv)
    testing.assert_fields({'qacc': acc}, {'qacc': expected_acc[lanes]}, 'solve_cg@training',
                          model=model_name, dtype=np.float32)
    np.testing.assert_array_equal(bit.ravel(), expected_bit[lanes].astype(np.int32), strict=True)
    return acc[:count]


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_accepted_endpoint(count, level, tmp_path):
    batch = build()
    mjm = batch.model
    mjm.opt.tolerance = 1200
    mjm.opt.iterations = 1
    first = testing.staged(mjm, batch.inputs, 'mj_fwdConstraint')
    mjm.opt.iterations = 2
    second = testing.staged(mjm, batch.inputs, 'mj_fwdConstraint')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, batch.inputs, model, np.float32)
    start = init_context(model, data, data.qacc_smooth)
    direction = -solve(model, data.qLD, data.qLDiagInv, start.Ma - data.qfrc_smooth - start.qfrc_constraint)
    end, alpha, delta = linesearch_result(model, data, replace(start, search=direction))
    grad = end.Ma - data.qfrc_smooth - end.qfrc_constraint
    diag = data.M[:, model.M_rowadr + model.M_rownnz - 1]
    ready = cg_continue(model, data, delta, grad, 1, 'validation')
    np.testing.assert_array_equal(ready, [row.solver_niter[0] == 2 for row in second])
    assert ready.sum() == 1 and (alpha > 0).all() and (delta < 0).all()
    index = np.arange(count)
    lane = (index + 1) % 2
    active = (index % 3 != 2).astype(np.int32)
    fields = (active, alpha[lane], delta[lane], start.qacc[lane], end.qacc[lane], diag[lane], grad[lane],
              np.ones(count, np.int32))
    reference = np.where(active[:, None], np.stack([row.qacc for row in first])[lane], start.qacc[lane])
    acc = _check(model, fields, reference, active & ready[lane], level, tmp_path, model_name='constraints')
    np.testing.assert_array_equal(acc, np.where(active[:, None], end.qacc[lane], start.qacc[lane]), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode', ['validation', 'training'])
def test_relative_gain_and_budget(level, mode, tmp_path):
    model, data, _ = initial_direction_case(np.float32)
    model = replace(model, opt=replace(model.opt, iterations=8, tolerance=1/16))
    position = np.array([.5, .75], np.float32)
    start = init_context(model, data, np.column_stack((position, 8192-position)))
    direction = np.array([[-1, 1], [1, -1]], np.float32)
    end, alpha, delta = linesearch_result(model, data, replace(start, search=direction))
    np.testing.assert_array_equal(end.cost, start.cost)
    np.testing.assert_array_equal(alpha, [-.5, .25])
    grad = end.Ma - data.qfrc_smooth - end.qfrc_constraint
    diag = data.M[:, model.M_rowadr + model.M_rownnz - 1]
    active = np.array([1, 1, 1, 1, 0], np.int32)
    completed = np.array([1, 1, 8, 7, 1], np.int32)
    lane = np.array([0, 1, 0, 0, 0])
    steps, changes = alpha[lane], delta[lane]
    rejected, zero_step, zero_change = linesearch_result(model, data, replace(start, search=np.zeros_like(direction)))
    steps[3], changes[3] = zero_step[0], zero_change[0]
    assert steps[3] == changes[3] == 0
    ready = cg_continue(model, data, delta, grad, 1, mode)[lane]
    ready[2] = cg_continue(model, data, delta, grad, 8, mode)[0]
    rejected_grad = rejected.Ma - data.qfrc_smooth - rejected.qfrc_constraint
    ready[3] = cg_continue(model, data, zero_change, rejected_grad, 7, mode)[0]
    gradients = grad[lane]
    gradients[3] = rejected_grad[0]
    fields = (active, steps, changes, start.qacc[lane], end.qacc[lane], diag[lane], gradients, completed)
    expected = np.where((active.astype(bool) & (changes < 0))[:, None], end.qacc[lane], start.qacc[lane])
    actual = _check(model, fields, expected, active & ready, level, tmp_path, mode)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_scaled_thresholds(level, tmp_path):
    model, data, _ = scalar_problem([0]*3, [0]*3, np.float32, tolerance=1, equality=True)
    diag = np.array([[4], [2], [2]], np.float32)
    grad = np.array([[4], [2], [1]], np.float32)
    changes = np.array([-2, -2, -4], np.float32)
    bits = cg_continue(model, data.replace(M=diag), changes, grad, 1, 'validation')
    np.testing.assert_array_equal(bits, [False, True, False])
    active = np.ones(3, np.int32)
    old, candidate = np.zeros_like(grad), np.ones_like(grad)
    fields = (active, candidate.ravel(), changes, old, candidate, diag, grad, active)
    _check(model, fields, candidate, bits, level, tmp_path)


@pytest.mark.simulator
@pytest.mark.compiled
def test_capacity_and_compilation():
    from neuron_sim.solver.cg import cg_accept_stop as segment
    from tests.support import kernel_contract_checks as _testing

    name = segment.BINDING.segment
    peak = _testing.check_capacity(name, 'constraints', 1)
    assert 0 < 2 * peak == _testing.check_capacity(name, 'constraints', 2)
    assert _testing.check_compiles(name, 'constraints') > 0
