"""Static Cholesky groups and interleaved, disconnected active blocks."""

import numpy as np
import pytest

from tests.primitives.test_cholesky_numeric_refresh import _check_numeric, _launch
from tests.primitives.test_chol import check_residual


def _systems(nenv, size, nrhs):
    rng = np.random.default_rng(1212 + nenv + size + nrhs)
    rank = rng.random((nenv, size)).argsort(axis=1)
    rank[-1] = np.argsort(np.r_[0:size:2, 1:size:2])
    count = np.full(nenv, size // 2)
    if nenv == 129:
        count[::3] = 2
        count[2:-1:3] = size - 2
    count[1:5] = [0, 1, size, size - 1]
    active = rank < count[:, None]
    sample = rng.uniform(-0.4, 0.4, (nenv, size, size))
    base = (sample @ sample.swapaxes(1, 2) + 2 * np.eye(size)).astype(np.float32)
    rhs = rng.normal(size=(nenv, size, nrhs)).astype(np.float32)

    def split(mask):
        return base * (mask[:, :, None] == mask[:, None, :])

    matrix = split(active)
    yield 'base', active, matrix, rhs
    inactive = ~active[:, :, None]
    other = np.where(inactive, 8 * matrix, matrix)
    yield 'inactive_matrix', active, other, rhs
    yield 'inactive_rhs', active, other, np.where(inactive, 32 - rhs, rhs)
    neighbors = np.arange(nenv) % 2 == 0
    neighbors[-1] = False
    yield 'neighbors', active, np.where(neighbors[:, None, None], 2 * matrix, matrix), rhs
    yield 'new_rhs', active, matrix, 1 - rhs
    yield 'new_matrix', active, 2 * matrix, rhs
    for name, mask in [('grow', rank <= count[:, None]), ('shrink', rank < count[:, None] - 1),
                       ('remap', np.roll(active, 1, axis=1))]:
        yield name, mask, split(mask), rhs
    yield 'restore', active, matrix, rhs


def _run(programs, matrix, rhs, selected):
    from neuron_sim.primitives.chol import kernel as _chol

    orders = selected.sum(axis=1)
    solution = np.full_like(rhs, np.nan)
    factor_ratio = 0.0
    for order in np.unique(orders[orders > 0]):
        env = np.flatnonzero(orders == order)
        rows = np.nonzero(selected[env])[1].reshape(len(env), order)
        block = matrix[env[:, None, None], rows[:, :, None], rows[:, None, :]]
        index = env[:, None], rows
        if order not in programs:
            programs[order] = _chol.build(nv=int(order), nrhs=rhs.shape[-1])
        lower, answer = _launch(programs[order], block, rhs[index])
        ratio = _check_numeric('lower', lower, np.linalg.cholesky(block.astype(np.float64)))
        factor_ratio = max(factor_ratio, ratio)
        assert answer.dtype == np.float32 and np.isfinite(answer).all()
        check_residual(block, answer, rhs[index], 'kernel')
        solution[index] = answer
    np.testing.assert_array_equal(np.isnan(solution).all(axis=2), ~selected)
    return solution, factor_ratio


def _check_active(matrix, rhs, active, solution):
    peak = np.zeros(3)
    bound = 16 * float(np.finfo(np.float32).eps)
    for env, mask in enumerate(active):
        if not mask.any():
            continue
        block = matrix[env][mask][:, mask].astype(np.float64)
        force = rhs[env, mask].astype(np.float64)
        actual = solution[env, mask].astype(np.float64)
        expected = np.linalg.solve(block, force)
        condition = np.linalg.cond(block, np.inf)
        forward = np.abs(actual - expected) / (bound * condition * (np.abs(expected) + 1))
        scale = np.abs(block) @ np.abs(actual) + np.abs(force) + 1
        residual = np.abs(block @ actual - force) / (bound * scale)
        assert condition <= 64 and forward.max() <= 1 and residual.max() <= 1, (env, mask, forward, residual)
        peak = np.maximum(peak, [condition, forward.max(), residual.max()])
    return peak


@pytest.mark.simulator
@pytest.mark.parametrize('grouped', [False, True], ids=['disconnected', 'grouped'])
@pytest.mark.parametrize('size', [6, 9])
@pytest.mark.parametrize('nrhs', [1, 3])
@pytest.mark.parametrize('nenv', [129, 133])
def test_active_blocks(grouped, size, nrhs, nenv):
    programs = {}
    peak = np.zeros(4)
    for name, active, matrix, rhs in _systems(nenv, size, nrhs):
        selected = active if grouped else np.ones_like(active)
        solution, factor_ratio = _run(programs, matrix, rhs, selected)
        peak = np.maximum(peak, [*_check_active(matrix, rhs, active, solution), factor_ratio])
        if name == 'base':
            if grouped and nenv == 133:
                assert np.count_nonzero(active.sum(axis=1) == size // 2) == 129
            baseline = solution.copy()
        elif name in ('inactive_matrix', 'inactive_rhs', 'restore'):
            np.testing.assert_array_equal(solution[active], baseline[active])
        elif name == 'neighbors':
            np.testing.assert_array_equal(solution[1::2], baseline[1::2])
            np.testing.assert_array_equal(solution[-1], baseline[-1])
            assert np.any(solution[active] != baseline[active])
        elif name in ('new_rhs', 'new_matrix'):
            assert np.all(np.any(solution[active] != baseline[active], axis=1))
