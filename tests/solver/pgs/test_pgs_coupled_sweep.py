"""Analytic two-row exits and scalar double-precision block checks, then shared execution cases for the NKI and lowered trn2 sweeps."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_coupled_sweep.reference import FIXED, FREE, INACTIVE, LOWER, UPPER, ZERO_RESPONSE, pgs_coupled_sweep
from neuron_sim.solver.pgs.pgs_coupled_sweep.reference import pgs_coupled_sweep as reference
from tests.constraint.core.test_efc_jac import compile_program


def _reference(matrix, rhs, lower, upper, initial, active, order, iterations):
    matrix, rhs, lower, upper, initial = (
        array.astype(np.float64) for array in (matrix, rhs, lower, upper, initial)
    )
    force = np.zeros_like(initial)
    residual = np.zeros_like(initial)
    state = np.full(initial.shape, INACTIVE)
    for env, block in enumerate(matrix):
        rows = []
        for row in order:
            if active[env, row]:
                if block[row, row] == 0:
                    state[env, row] = ZERO_RESPONSE
                else:
                    rows.append(row)
                    force[env, row] = initial[env, row]
        for _ in range(iterations):
            for row in rows:
                gradient = sum(block[row, col] * force[env, col] for col in rows) - rhs[env, row]
                value = force[env, row] - gradient / block[row, row]
                force[env, row] = min(upper[env, row], max(lower[env, row], value))
        for row in rows:
            residual[env, row] = sum(block[row, col] * force[env, col] for col in rows) - rhs[env, row]
            if lower[env, row] == upper[env, row]:
                state[env, row] = FIXED
            elif force[env, row] <= lower[env, row]:
                state[env, row] = LOWER
            elif force[env, row] >= upper[env, row]:
                state[env, row] = UPPER
            else:
                state[env, row] = FREE
    return force, residual, state


def _reference_check(inputs, order, iterations, expected=None):
    initial = inputs[4].copy()
    if expected is None:
        expected = _reference(*inputs, order, iterations)
    with np.errstate(divide='raise', invalid='raise'):
        result = pgs_coupled_sweep(*inputs, order, iterations)
    np.testing.assert_array_equal(inputs[4], initial)
    assert result[0].dtype == result[1].dtype == initial.dtype
    assert np.issubdtype(result[2].dtype, np.integer)
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, target)
    return result


def _pair(dtype, rhs, lower, upper, initial, coupling=1):
    block = [[2, coupling], [coupling, 2]]
    values = [np.array([value], dtype) for value in (block, rhs, lower, upper, initial)]
    return *values, np.ones((1, 2), bool)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order, force, residual, state', [
    ((0, 1), [1, 1], [-1, 0], [UPPER, FREE]),
    ((1, 0), [1, 1.5], [-0.5, 1], [UPPER, FREE]),
])
def test_project_before_next_row(dtype, order, force, residual, state):
    """Forward row 1 sees 1, not the old 0 or the unprojected 2."""
    inputs = _pair(dtype, [4, 3], [-1, 0.75], [1, 3], [0, 0])
    _reference_check(inputs, order, 1, ([force], [residual], [state]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations, force, residual, state', [
    (1, [-1, 2.5], [-4.5, 0], [LOWER, FREE]),
    (2, [1, 3.5], [-1.5, 0], [UPPER, FREE]),
])
def test_switch_bounds(dtype, iterations, force, residual, state):
    inputs = _pair(dtype, [0, 6], [-1, -4], [1, 4], [0, -3], coupling=-1)
    _reference_check(inputs, (0, 1), iterations, ([force], [residual], [state]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_continuous_warm_start(dtype):
    inputs = _pair(dtype, [2, 4], [-np.inf, 0], [np.inf, 5], [3, 1])
    first = _reference_check(inputs, (0, 1), 1, ([[0.5, 1.75]], [[0.75, 0]], [[FREE, FREE]]))
    expected = ([[0.125, 1.9375]], [[0.1875, 0]], [[FREE, FREE]])
    _reference_check(inputs, (0, 1), 2, expected)
    _reference_check((*inputs[:4], first[0], inputs[5]), (0, 1), 1, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations', [0, 1, 3])
def test_padding_zero_response_and_fixed(dtype, iterations):
    matrix = np.array([[[2, np.nan, 0, 1], [np.nan] * 4, [0, np.nan, 0, 0], [1, np.nan, 0, 2]]], dtype)
    vectors = np.array([[2, np.nan, 7, 1], [-1, np.nan, 2, 1], [1, np.nan, 4, 1], [3, 8, 6, -2]], dtype)
    inputs = (matrix, *vectors[:, None, :], np.array([[True, False, True, True]]))
    _reference_check(inputs, (2, 1, 3, 0), iterations)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2])
def test_mixed_sign_batch_permutation(dtype, nenv, iterations):
    block = np.array([[4, 1, -1, 0], [1, 4, 1, -1], [-1, 1, 4, 1], [0, -1, 1, 4]], dtype)
    matrix = np.tile(block, (nenv, 1, 1))
    matrix[1::2, 0, 1] = matrix[1::2, 1, 0] = -1
    rng = np.random.default_rng(169)
    rhs, initial = rng.integers(-6, 7, size=(2, nenv, 4)).astype(dtype)
    active = rng.random(rhs.shape) > 0.25
    active[0] = True
    active[1::7] = False
    inputs = (matrix, rhs, np.full_like(rhs, -1), np.full_like(rhs, 2), initial, active)
    order = np.array([2, 0, 3, 1])
    result = _reference_check(inputs, order, iterations)
    perm = rng.permutation(nenv)
    shuffled = tuple(array[perm] for array in inputs)
    _reference_check(shuffled, order, iterations, tuple(array[perm] for array in result))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order, iterations', [((1, 0), -1), ((0, 0), 1), ((0,), 1), ((0, 2), 1)])
def test_invalid_schedule(dtype, order, iterations):
    inputs = _pair(dtype, [1, 2], [0, 0], [1, 1], [0, 0])
    with pytest.raises(ValueError):
        pgs_coupled_sweep(*inputs, order, iterations)


CASES = [(order, steps) for rows in (2, 4) for order in (tuple(range(rows)), tuple(reversed(range(rows))))
         for steps in (1, 3)] + [((2, 0, 3, 1), 0)]


def _frame(nenv, rows):
    rng = np.random.default_rng(116)
    block = rng.uniform(-.35, .35, (nenv, rows, rows)).astype(np.float32)
    matrix = block + block.transpose(0, 2, 1)
    indices = np.arange(rows)
    matrix[:, indices, indices] = rng.uniform(3, 5, (nenv, rows))
    rhs = rng.uniform(-4, 4, (nenv, rows)).astype(np.float32)
    seed = rng.uniform(-2, 2, rhs.shape).astype(np.float32)
    lower, upper = np.full_like(rhs, -1.), np.full_like(rhs, 1.)
    active = np.ones_like(rhs, bool)
    if rows == 2:
        matrix[0], rhs[0], lower[0], upper[0], seed[0] = [[2, 1], [1, 2]], [4, 3], [-1, .75], [1, 3], 0
    if nenv > 1:
        if rows == 2:
            matrix[1], rhs[1], lower[1], upper[1], seed[1] = [[2, -1], [-1, 2]], [0, 6], [-1, -4], [1, 4], [0, -3]
        matrix[2, 0, 0] = 0
        seed[2, 0], rhs[2, 0] = np.inf, np.nan
        active[3, 1] = False
        matrix[3, 1, :], matrix[3, :, 1] = np.nan, np.inf
        lower[3, 1], upper[3, 1], seed[3, 1] = np.nan, np.nan, np.nan
        lower[4, 0] = upper[4, 0] = .375
        lower[5], upper[5] = -np.inf, np.inf
        if nenv > 7:
            active[6] = False
            rhs[7, 0] = np.nan
            rhs[8, 0] = np.inf
    return SimpleNamespace(nenv=nenv, matrix=matrix, rhs=rhs, lower=lower, upper=upper,
                           efc_force=seed, efc_active=active)


def _check(data, order, steps, actual, frame):
    with np.errstate(invalid='ignore'):
        expected = reference(data.matrix, data.rhs, data.lower, data.upper, data.efc_force, data.efc_active,
                             order, steps)
    np.testing.assert_array_equal(actual[2], expected[2])
    dead = np.isin(expected[2], [INACTIVE, ZERO_RESPONSE])
    for name, result, target in zip(('force', 'residual'), actual[:2], expected[:2], strict=True):
        np.testing.assert_array_equal(result[dead], 0.)
        if name == 'force':
            exact = (expected[2] == FIXED) | (steps == 0)
            np.testing.assert_array_equal(result[exact], target[exact])
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        assert np.isfinite(result[finite]).all()
        ratio = np.zeros_like(target, np.float64)
        values = target[finite].astype(np.float64)
        ratio[finite] = abs(result[finite] - values) / (abs(values) + 1)
        env, row = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, f'{name} error at env {env}, row {row}'
    if len(order) == 2 and steps == 1:
        forward = order == (0, 1)
        np.testing.assert_array_equal(actual[0][0], [1, 1] if forward else [1, 1.5])
        np.testing.assert_array_equal(actual[1][0], [-1, 0] if forward else [-.5, 1])
    if data.nenv > 1 and order == (0, 1):
        assert actual[0][1, 0] == (-1 if steps == 1 else 1)


def exercise(order, steps, nenv, launch, group=1):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_coupled_sweep import kernel as pgs_coupled_sweep

    rows = len(order)
    kernel = pgs_coupled_sweep.build(G=group, rows=rows, order=order, iterations=steps)
    assert kernel.reads == ('matrix', 'rhs', 'lower', 'upper', 'efc_force', 'efc_active')
    assert kernel.writes == ('efc_force', 'residual', 'state')
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == 9
    data = _frame(nenv, rows)
    previous = None
    for frame in range(2 if nenv > 1 else 1):
        if frame:
            data.efc_active[-1, 0] = False
            data.matrix[-1, 0, :] = data.matrix[-1, :, 0] = np.nan
            data.efc_force[-1, 0] = np.inf
            data.rhs[-1, 1] = -9
            data.lower[-1, 1] = data.upper[-1, 1] = -.625
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            outputs = launch(kernel, args, frame, index)
            for result, dtype in zip(outputs, (np.float32, np.float32, np.int32), strict=True):
                assert result.shape == (128, group, 1, rows) and result.dtype == dtype
            batches.append(outputs)
        assert len(batches) == (nenv + 128 * group - 1) // (128 * group)
        actual = tuple(np.concatenate(parts).reshape(-1, rows)[:nenv] for parts in zip(*batches, strict=True))
        _check(data, order, steps, actual, frame)
        if previous is not None:
            for before, after in zip(previous, actual, strict=True):
                np.testing.assert_array_equal(before[:-1], after[:-1])
            assert previous[2][-1, 0] != INACTIVE and actual[2][-1, 0] == INACTIVE
        previous = actual


@pytest.mark.simulator
@pytest.mark.parametrize('order, steps', CASES)
@pytest.mark.parametrize('nenv, group', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_sweep(order, steps, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    def launch(kernel, args, frame, index):
        with _testing.simulator_only(), np.errstate(invalid='ignore'):
            return kernel.simulate_batch(*args)

    exercise(order, steps, nenv, launch, group)


@pytest.mark.simulator
@pytest.mark.parametrize('order, steps', [((0, 0), 1), ((0, 2), 1), ((0., 1.), 1), ((1, 0), -1)])
def test_kernel_invalid_schedule(order, steps):
    from neuron_sim.solver.pgs.pgs_coupled_sweep import kernel as pgs_coupled_sweep

    with pytest.raises(ValueError):
        pgs_coupled_sweep.build(order=order, iterations=steps)


@pytest.mark.simulator
def test_reject_diagonal_only(monkeypatch):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_coupled_sweep import kernel as pgs_coupled_sweep

    def omit_coupling(cx, coefficients, force, active):
        return cx.binary('fill', force.cols(0), 0.)

    monkeypatch.setattr(pgs_coupled_sweep, '_other', omit_coupling)
    kernel = pgs_coupled_sweep.build(order=(0, 1), iterations=1)
    data = _frame(1, 2)
    with _testing.simulator_only():
        outputs = kernel.simulate_batch(*next(kernel.batches(data)))
    actual = tuple(output[:1, 0, 0] for output in outputs)
    np.testing.assert_array_equal(actual[0][0], [1, 1.5])
    with pytest.raises(AssertionError, match='force error at env 0, row 1'):
        _check(data, (0, 1), 1, actual, 0)


@pytest.mark.compiled
@pytest.mark.parametrize('order, steps', CASES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_sweep(tmp_path, order, steps, nenv):
    def launch(kernel, args, frame, index):
        folder = tmp_path / f'{frame}-{index}'
        folder.mkdir()
        outputs, seconds, counts = compile_program(kernel, args, folder)
        assert counts['TENSOR_TENSOR'] > 0
        return outputs

    exercise(order, steps, nenv, launch)
