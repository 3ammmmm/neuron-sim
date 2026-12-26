"""Preflight the resident Cholesky pair on two humanoid Newton systems."""

from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from tests.support.chip_probe import resources
from tests.support.cases.humanoid_contact_trace import HUMANOID, record
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_2 import _search
from tests.primitives.test_chol import verify
from tests.solver.newton_directions.test_humanoid_newton_first_direction import QUADRATIC, metrics, mjref
from tests.solver.newton_directions.test_humanoid_newton_first_direction import snapshot as snapshot
from tests.primitives.test_chol import check_residual


@pytest.fixture(scope='module')
def systems(snapshot):
    model, variants = snapshot
    _, (initial_point, initial_grad, initial_direction), (start, _, first) = variants[0]
    np.testing.assert_array_equal(start, initial_point)
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, _ = record(recipe, np.float32)
    mjm, source = initial.restore()
    source, = testing.staged(mjm, [source], 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    mjm.opt.iterations, mjm.opt.ls_iterations = 1, 3
    with pytest.MonkeyPatch.context() as monkeypatch:
        witness = _search(mjm, source, start, first, 3, monkeypatch)
    assert witness.accepted is witness.last_trial and witness.accepted.probe.alpha > 0 and witness.delta_cost < 0
    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(mjm, source, mass)
    jac = mjref.efc_J_dense(mjm, source)
    points = start, witness.accepted.qacc
    matrices, gradients, states = [], [], []
    for point in points:
        probe = copy(source)
        mujoco.mj_constraintUpdate(mjm, probe, jac @ point.astype(np.float64) - probe.efc_aref, None)
        weights = probe.efc_D * (probe.efc_state == QUADRATIC)
        matrix = mass + jac.T @ (weights[:, None] * jac)
        grad = mass @ point - probe.qfrc_smooth - jac.T @ probe.efc_force
        if point is start:
            np.testing.assert_array_equal(grad, initial_grad)
            np.testing.assert_array_equal(np.linalg.solve(matrix, -grad), initial_direction)
        matrices.append((np.tril(matrix) + np.tril(matrix, -1).T).astype(np.float32))
        gradients.append(grad.astype(np.float32))
        states.append(probe.efc_state.copy())

    table = metrics.Tolerances.load()

    def score(index, direction, grad=None):
        return metrics.check_newton_direction(mjm, source, points[index], 'solve_newton@validation', table, 'kernel',
                                              model='humanoid', search=direction, grad=grad, state=states[index])

    return np.stack(matrices), np.stack(gradients), score


def _distinguish(matrix, rhs):
    old, current = matrix.astype(np.float64)
    previous, new = rhs.astype(np.float64)
    np.linalg.cholesky([old, current])
    expected = np.linalg.solve(current, new)
    stale = (np.linalg.solve(old, new), np.linalg.solve(current, previous), np.linalg.solve(old, previous),
             new / current.diagonal()[:, None])
    for wrong in stale:
        assert np.isfinite(wrong).all() and not np.array_equal(wrong, expected)
        with pytest.raises(AssertionError):
            check_residual(current[None], wrong[None], new[None], 'kernel')


def _build(size, group):
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv

    with (patch.object(_chol, 'emit_factor', wraps=_chol.emit_factor) as factor,
          patch.object(_chol, 'emit_solve', wraps=_chol.emit_solve) as solve):
        kernel = _chol.build(nv=size, G=group, nrhs=1)
    factor.assert_called_once()
    solve.assert_called_once()
    context, matrix = factor.call_args.args
    caller, lower, inverse, rhs = solve.call_args.args
    assert caller is context and lower is matrix
    assert matrix.shape == (size, size) and inverse.shape == rhs.shape == (size, 1)
    assert 0 < kernel.sbuf_peak == context.peak <= context.slot_bytes <= _conv.CAPACITY
    return kernel, context.slot_bytes


def _compile(kernel, slot_bytes, args, folder, monkeypatch, record_property):
    from tests.support import compiled

    compile_neff = compiled._compile_bir_to_neff

    def allocate(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    started = perf_counter()
    with patch.object(compiled, '_compile_bir_to_neff', allocate):
        path, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(path) == folder / 'kernel.neff'
    stats = resources(folder)
    assert stats['neff_bytes'] > 0 and 0 < stats['sbuf_bytes_per_partition'] <= slot_bytes
    assert stats['instructions'] == kernel.instructions
    stats.update(model='humanoid', order=args[0].shape[-1], G=kernel.G, emitted=kernel.instructions,
                 live_bytes=kernel.sbuf_peak, slot_bytes=slot_bytes, seconds=perf_counter() - started)
    record_property(folder.name, str(stats))
    for name, arg in zip(('matrix_input', 'rhs_input'), args, strict=True):
        np.testing.assert_array_equal(np.load(folder / 'sg00' / f'{name}.npy'), arg, strict=True)
    for index, output in enumerate(outputs):
        np.testing.assert_array_equal(np.load(folder / 'sg00' / f'output_{index}-birsim.npy'), output, strict=True)
    return outputs


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('count,order', [(1, 6), (7, 6), (7, None), (129, None)])
def test_resident_newton_pair(systems, level, count, order, tmp_path, monkeypatch, record_property):
    import nki

    from tests.support import kernel_contract_checks as _testing

    matrices, gradients, score = systems
    size = order or gradients.shape[1]
    matrix, rhs = matrices[:, :size, :size], -gradients[:, :size, None]
    np.testing.assert_array_equal(matrix, matrix.swapaxes(1, 2))
    _distinguish(matrix, rhs)
    group = (count + 127) // 128
    kernel, slot_bytes = _build(size, group)
    rounds = np.zeros(128 * group, dtype=int)
    rounds[:count] = 1 - np.arange(count) % 2
    cases = {'mixed': (1, 1)}
    if count > 1:
        cases.update(old_gradient=(1, 0), old_curvature=(0, 1))
    for name, (hessian, gradient) in cases.items():
        batch = matrix[rounds], rhs[rounds]
        batch[0][count - 1], batch[1][count - 1] = matrix[hessian], rhs[gradient]
        args = tuple(array.reshape(shape).copy() for array, shape in zip(batch, kernel.shapes, strict=True))
        if level == 'nki':
            with _testing.simulator_only():
                outputs = nki.simulate(kernel.function)(*args)
        else:
            outputs = _compile(kernel, slot_bytes, args, tmp_path / name, monkeypatch, record_property)
        for arg, bank, index in zip(args, (matrix, rhs), (hessian, gradient), strict=True):
            indices = rounds.copy()
            indices[count - 1] = index
            np.testing.assert_array_equal(arg.reshape(-1, *bank.shape[1:]), bank[indices], strict=True)
        lower, failed, solution = outputs
        assert lower.shape == args[0].shape and solution.shape == args[1].shape
        assert lower.dtype == solution.dtype == np.float32 and failed.dtype == np.int32
        assert failed.shape == (128, group, 1, 1)
        np.testing.assert_array_equal(failed, 0)
        np.testing.assert_array_equal(np.triu(lower, 1), 0)
        assert np.all(lower.diagonal(axis1=-2, axis2=-1) > 0)
        actual = solution.reshape(batch[1].shape)
        if order is not None:
            error = verify(outputs, *args)
        else:
            factor = lower.reshape(batch[0].shape).astype(np.float64)
            identity = np.broadcast_to(np.eye(size), factor.shape)
            factor_error = check_residual(batch[0], identity, factor @ factor.swapaxes(1, 2), 'kernel')
            record_property(name + '_factor_residual', float(factor_error))
            error = check_residual(batch[0], actual, batch[1], 'kernel')
        record_property(name + '_residual', float(error))
        if name == 'mixed':
            baseline = actual.copy()
            if order is None:
                for lane, index in enumerate(rounds[:count]):
                    results = score(index, actual[lane, :, 0], -batch[1][lane, :, 0])
                    assert {result.field for result in results} == {'newton:search', 'newton:grad'}
                    assert all(result.ok for result in results), [result.line() for result in results]
                    if lane < 2:
                        for result in results:
                            record_property(f'round_{index + 1}_{result.field}', (result.err, result.tol))
        else:
            last = count - 1
            unchanged = np.arange(len(actual)) != last
            np.testing.assert_array_equal(actual[unchanged], baseline[unchanged])
            with pytest.raises(AssertionError):
                check_residual(matrix[1:], actual[last:last + 1], rhs[1:], 'kernel')
            if order is None:
                rejected, = score(1, actual[last, :, 0])
                assert rejected.field == 'newton:search' and not rejected.ok and np.isfinite(rejected.err)
