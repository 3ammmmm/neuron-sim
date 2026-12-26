"""Independent finite-sweep answers and actual NKI launches of the scalar PGS kernel.

The compiled cases run finite scalar PGS sweeps in trn2 compiler-side simulation.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests.support.solver.pgs_scalar_sweep import pgs_scalar_sweep


@dataclass(frozen=True)
class Ports:
    matrix: np.ndarray
    rhs: np.ndarray
    efc_force: np.ndarray
    efc_active: np.ndarray
    unilateral: np.ndarray
    residual: np.ndarray

    replace = replace

    @property
    def nenv(self):
        return len(self.rhs)

    @property
    def dtype(self):
        return self.rhs.dtype


def _single(matrix, rhs, seed, unilateral):
    matrix, rhs, seed = (np.array([values], np.float32) for values in (matrix, rhs, seed))
    return Ports(matrix, rhs, seed, np.ones_like(rhs, bool), np.array([unilateral], bool), np.empty_like(rhs))


def _check(data, iterations, expected=None, group=1, kernel=None, launch=True):
    """``launch=False``: no kernel work (efc_force and residual are empty), so nothing launches."""
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs import pgs_scalar

    if kernel is None:
        kernel = pgs_scalar.build(G=group, rows=data.rhs.shape[1], iterations=iterations)
    assert isinstance(kernel, _conv.Kernel)
    initial = data.efc_force.copy()
    with _testing.simulator_only(launch), patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch) as launches:
        result = kernel.simulate(data)
    assert launches.call_count == ((data.nenv + 128 * group - 1) // (128 * group) if launch else 0)
    if data.rhs.size:
        assert kernel.instructions['DMA'] == 7 and kernel.instructions['Vector'] > 0
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    np.testing.assert_array_equal(data.efc_force, initial)
    force, residual = pgs_scalar_sweep(data.matrix, data.rhs, initial, data.efc_active, data.unilateral, iterations)
    _testing.assert_kernel_fields('solve_cg@training', '*', {'efc_force': result.efc_force}, {'efc_force': force})
    np.testing.assert_array_equal(result.residual, residual, strict=True)
    if expected is not None:
        np.testing.assert_array_equal(result.efc_force, [expected[0]])
        np.testing.assert_array_equal(result.residual, [expected[1]])
    active = data.efc_active
    np.testing.assert_array_equal(result.efc_force[~active], 0)
    np.testing.assert_array_equal(result.residual[~active], 0)
    if iterations:
        assert np.all(result.efc_force[active & data.unilateral] >= 0)
        for env in np.flatnonzero(active.any(axis=1)):
            indices = np.flatnonzero(active[env])
            last = indices[-1]
            values = result.efc_force[env, indices].astype(np.float64)
            gradient = data.matrix[env, last, indices] @ values - data.rhs[env, last]
            assert gradient == result.residual[env, last]
            if data.unilateral[env, last] and values[-1] == 0:
                assert gradient >= 0
            else:
                assert gradient == 0
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('target, unilateral, force, residual', [
    (-10, False, -2.5, 0), (-10, True, 0, 10), (10, True, 2.5, 0), (0, True, 0, 0),
])
def test_signed_projection(target, unilateral, force, residual):
    _check(_single([[4]], [target], [3], [unilateral]), 1, ([force], [residual]))


@pytest.mark.simulator
@pytest.mark.parametrize('iterations, force, residual', [
    (0, [-1, 4], [1, 11]), (1, [0, -2], [-3, 0]), (2, [1.5, -2.75], [-0.75, 0]),
])
def test_projection_then_release(iterations, force, residual):
    data = _single([[2, 1], [1, 2]], [1, -4], [-1, 4], [True, False])
    _check(data, iterations, (force, residual))


@pytest.mark.simulator
@pytest.mark.parametrize('iterations, force, residual', [
    (1, [1, 1.5], [1.5, 0]), (2, [0.25, 1.875], [0.375, 0]), (3, [0.0625, 1.96875], [0.09375, 0]),
])
def test_shared_dof_order(iterations, force, residual):
    from neuron_sim.solver.pgs import pgs_scalar

    jacobian = np.array([[1, 1, 0], [0, 1, 1]], np.float32)
    matrix = jacobian @ jacobian.T
    forward = _single(matrix, [2, 4], [0, 0], [False, True])
    reverse = _single(matrix[::-1, ::-1], [4, 2], [0, 0], [True, False])
    kernel = pgs_scalar.build(rows=2, iterations=iterations)
    first = _check(forward, iterations, (force, residual), kernel=kernel)
    second = _check(reverse, iterations, ([2, 0], [0, 0]), kernel=kernel)
    assert not np.array_equal(first.efc_force, second.efc_force[:, ::-1])
    if iterations == 1:
        synchronous = forward.rhs / np.diagonal(forward.matrix, axis1=1, axis2=2)
        assert not np.array_equal(first.efc_force, synchronous)


def _mixed(nenv):
    env = np.arange(nenv)
    matrix = np.tile(np.array([[2, 1, -1], [1, 4, 1], [-1, 1, 4]], np.float32), (nenv, 1, 1))
    matrix[:, 0, 2] = matrix[:, 2, 0] = np.where(env % 2, 1, -1)
    rhs = np.column_stack((env % 11 - 5, env % 7 - 3, env % 5 - 2)).astype(np.float32)
    seed = np.column_stack((env % 3, env % 4 - 2, env % 9 - 4)).astype(np.float32)
    active = np.column_stack((env % 4 != 3, env % 4 < 2, env % 4 != 3))
    unilateral = np.column_stack((env % 2 == 1, env % 3 == 1, env % 2 == 0))
    matrix[~active] = matrix.swapaxes(1, 2)[~active] = np.nan
    rhs[~active] = seed[~active] = np.nan
    return Ports(matrix, rhs, seed, active, unilateral, np.empty_like(rhs))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, group', [(1, 1), (7, 1), (129, 1), (129, 2)])
@pytest.mark.parametrize('iterations', [0, 2])
def test_tail_isolation(nenv, group, iterations):
    from neuron_sim.solver.pgs import pgs_scalar

    data = _mixed(nenv)
    kernel = pgs_scalar.build(G=group, rows=3, iterations=iterations)
    before = _check(data, iterations, group=group, kernel=kernel)
    data.rhs[-1, 0] += 32
    data.efc_force[-1, 0] -= 8
    data.matrix[-1, 0, 0] = 4
    after = _check(data, iterations, group=group, kernel=kernel)
    for name in ('efc_force', 'residual'):
        original, changed = getattr(before, name), getattr(after, name)
        np.testing.assert_array_equal(original[:-1], changed[:-1])
        assert not np.array_equal(original[-1], changed[-1])


@pytest.mark.simulator
def test_no_rows():
    values = np.empty((7, 0), np.float32)
    masks = np.empty((7, 0), bool)
    _check(Ports(np.empty((7, 0, 0), np.float32), values, values, masks, masks, values), 2, launch=False)


@pytest.mark.simulator
def test_negative_budget():
    from neuron_sim.solver.pgs import pgs_scalar

    with pytest.raises(ValueError, match='nonnegative'):
        pgs_scalar.build(rows=2, iterations=-1)


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    return compiled.fresh()


def _inputs(nenv):
    jacobian = np.array([[1, 1, 0], [0, 1, 1]], np.float32)
    matrix = np.tile(jacobian @ jacobian.T, (nenv, 1, 1))
    scale = np.arange(1, nenv + 1, dtype=np.float32)
    rhs = np.column_stack((2 * scale, 4 * scale))
    seed = np.zeros_like(rhs)
    active = np.ones_like(rhs, bool)
    unilateral = np.tile([False, True], (nenv, 1))
    if nenv > 1:
        rhs[1], seed[1], unilateral[1] = [1, -4], [3, 4], [True, False]
        unilateral[2] = False
        rhs[2, 1] = -4
        active[3, 0] = False
        active[4] = False
        seed[3:5] = 5
        rhs[5], seed[5] = [2, -4], [0, 2]
        seed[-1, 1] = 1
    return SimpleNamespace(nenv=nenv, matrix=matrix, rhs=rhs, efc_force=seed, efc_active=active, unilateral=unilateral)


def _reference(data, iterations):
    force = np.where(data.efc_active, data.efc_force, 0).astype(np.float64)
    residual = np.zeros_like(force)
    for env, matrix in enumerate(data.matrix.astype(np.float64)):
        rows = np.flatnonzero(data.efc_active[env])
        gradient = matrix @ force[env] - data.rhs[env]
        for _ in range(iterations):
            for row in rows:
                old = force[env, row]
                new = old - gradient[row] / matrix[row, row]
                if data.unilateral[env, row]:
                    new = max(0, new)
                gradient += matrix[:, row] * (new - old)
                force[env, row] = new
        residual[env, rows] = gradient[rows]
    return force.astype(np.float32), residual.astype(np.float32)


def _run(compiler, kernel, data, iterations, folder):
    from tests.support import kernel_contract_checks as _testing

    expected = _reference(data, iterations)
    numpy_ref = pgs_scalar_sweep(data.matrix, data.rhs, data.efc_force, data.efc_active, data.unilateral, iterations)
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = compiler.instruction_counts(artifacts)
        assert counts.get('TENSOR_TENSOR', 0) > 0
        assert len(outputs) == 2
        for output in outputs:
            assert output.shape == (128, 1, 1, 2) and output.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    force, residual = (np.concatenate(parts)[:data.nenv, 0, 0] for parts in zip(*batches, strict=True))
    _testing.assert_kernel_fields('solve_cg@training', '*', {'efc_force': force}, {'efc_force': numpy_ref[0]})
    np.testing.assert_array_equal(residual, numpy_ref[1], strict=True)
    np.testing.assert_array_equal(force, expected[0], strict=True)
    np.testing.assert_array_equal(residual, expected[1], strict=True)
    return force, residual


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [1, 2, 3])
def test_compiled_sweeps(compiler, tmp_path, nenv, iterations):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs import pgs_scalar

    kernel = pgs_scalar.build(G=1, rows=2, iterations=iterations)
    assert kernel.reads == ('matrix', 'rhs', 'efc_force', 'efc_active', 'unilateral')
    assert kernel.writes == ('efc_force', 'residual')
    assert kernel.shapes == ((128, 1, 2, 2),) + ((128, 1, 1, 2),) * 4
    assert kernel.dtypes == (np.float32,) * 3 + (np.int32,) * 2
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    data = _inputs(nenv)
    force, residual = _run(compiler, kernel, data, iterations, tmp_path / 'initial')
    first = 4.0 ** (1 - iterations)
    np.testing.assert_array_equal(force[0], [first, 2 - first / 2])
    np.testing.assert_array_equal(residual[0], [1.5 * first, 0])
    if nenv > 1:
        released = 2 - 2 * first
        np.testing.assert_array_equal(force[1], [released, -2 - released / 2])
        np.testing.assert_array_equal(residual[1], [-3 * first, 0])
        assert force[5, 1] == 0 and residual[5, 1] > 0
        data.matrix[-1, 0, 0] = 4
        changed = _run(compiler, kernel, data, iterations, tmp_path / 'changed')
        for before, after in zip((force, residual), changed, strict=True):
            np.testing.assert_array_equal(before[:-1], after[:-1], strict=True)
            assert not np.array_equal(before[-1], after[-1])
