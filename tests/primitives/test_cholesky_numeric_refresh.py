"""Reuse the program, never a previous system's numeric factors."""

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.primitives.chol.static import MIN_DIAGONAL
from tests.primitives.test_chol import check_residual


def _rounds(nenv, pattern, nrhs):
    size = len(pattern)
    rng = np.random.default_rng(996 + size)
    edges = np.tril(rng.uniform(0.05, 0.12, (nenv, size, size)), -1) * pattern
    base = (edges + edges.swapaxes(1, 2)).astype(np.float32)
    diagonal = np.arange(size)
    base[:, diagonal, diagonal] = 3 + base.sum(axis=2)
    rhs = rng.uniform(0.5, 1.5, (nenv, size, nrhs)).astype(np.float32)
    active = np.arange(nenv) % 3 == 0
    active[-1] = True
    yield 'base', base, rhs, active
    for change in ('diagonal', 'off_diagonal', 'both'):
        matrix = base.copy()
        force = rhs.copy()
        if change != 'off_diagonal':
            matrix[active] += np.eye(size, dtype=np.float32)
        if change != 'diagonal':
            matrix[active] -= 2 * (base[active] * ~np.eye(size, dtype=bool))
        if change == 'both':
            force[active] = 0.25 - rhs[active]
        np.testing.assert_array_equal(matrix != 0, base != 0)
        yield change, matrix, force, active
        yield 'restore', base, rhs, active


def _reference(matrix, rhs):
    lower = matrix.astype(np.float64)
    forces = np.ascontiguousarray(rhs.swapaxes(1, 2), dtype=np.float64)
    solution = np.empty_like(forces)
    for factor, force, answer in zip(lower, forces, solution, strict=True):
        assert mujoco.mju_cholFactor(factor, MIN_DIAGONAL) == len(factor)
        for result, vector in zip(answer, force, strict=True):
            mujoco.mju_cholSolve(result, factor, vector)
    return np.tril(lower), solution.swapaxes(1, 2)


def _check_numeric(field, actual, reference):
    assert actual.shape == reference.shape and actual.dtype == np.float32
    ratio = (np.abs(actual - reference) / (1 + np.abs(reference))).max() / (16 * np.finfo(np.float32).eps)
    assert ratio <= 1, f'{field}: {ratio} times the float32 bound'
    return float(ratio)


def _check_isolation(outputs, baseline, active, restored):
    for current, original in zip(outputs, baseline, strict=True):
        if restored:
            np.testing.assert_array_equal(current, original)
        else:
            np.testing.assert_array_equal(current[~active], original[~active])
            assert np.all(np.any((current != original).reshape(len(active), -1), axis=1)[active])


def _launch(kernel, matrix, rhs):
    from tests.support import kernel_contract_checks as _testing

    chunks = []
    for start in range(0, len(matrix), 128):
        indices = np.arange(start, start + 128)
        indices[indices >= len(matrix)] = 0
        ports = tuple(array[indices].reshape(shape) for array, shape in zip((matrix, rhs), kernel.shapes, strict=True))
        with _testing.simulator_only():
            lower, failed, solution = kernel.simulate_batch(*ports)
        assert lower.shape == ports[0].shape and solution.shape == ports[1].shape
        assert failed.shape == (128, 1, 1, 1) and failed.dtype == np.int32
        np.testing.assert_array_equal(failed, 0)
        chunks.append((lower[:, 0], solution[:, 0]))
    return tuple(np.concatenate(parts)[:len(matrix)] for parts in zip(*chunks, strict=True))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('size,nrhs', [(3, 1), (3, 3), (6, 1), (6, 3), (9, 2)])
def test_cholesky_refresh(nenv, size, nrhs, record_property):
    from neuron_sim.primitives.chol import kernel as _chol

    kernel = _chol.build(nv=size, nrhs=nrhs)
    pattern = np.ones((size, size), dtype=bool)
    if size == 9:
        pattern = np.abs(np.subtract.outer(np.arange(size), np.arange(size))) <= 2
    peak = 0.
    for change, matrix, rhs, active in _rounds(nenv, pattern, nrhs):
        expected, answer = _reference(matrix, rhs)
        lower, solution = _launch(kernel, matrix, rhs)
        np.testing.assert_array_equal(np.triu(lower, 1), 0)
        assert np.all(lower.diagonal(axis1=1, axis2=2) > 0)
        peak = max(peak, _check_numeric('lower', lower, expected), _check_numeric('solution', solution, answer))
        factor = lower.astype(np.float64)
        check_residual(matrix, np.broadcast_to(np.eye(size), matrix.shape), factor @ factor.swapaxes(1, 2), 'kernel')
        check_residual(matrix, solution, rhs, 'kernel')
        if change == 'base':
            baseline = lower.copy(), solution.copy()
            continue
        _check_isolation((lower, solution), baseline, active, change == 'restore')
        if change != 'restore':
            stale = lower.copy()
            stale[-1] = baseline[0][-1]
            with pytest.raises(AssertionError, match='lower:'):
                _check_numeric('lower', stale, expected)
    record_property('max_float32_bound_ratio', peak)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mass_refresh(nenv, monkeypatch, record_property):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m

    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    mjm = testing.model('pendula')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.make_data(model, nenv, np.float32)
    rows = np.repeat(np.arange(model.nv), model.M_rownnz)
    cols = model.M_colind
    pattern = np.zeros((model.nv, model.nv), dtype=bool)
    pattern[rows, cols] = True
    kernels = factor_m.build(model), solve_m.build(model)
    table = metrics.CaseTolerances(metrics.Tolerances.load(), {})
    states = [mujoco.MjData(mjm) for _ in range(nenv)]
    peak = 0.

    def run(state, kernel):
        with _testing.simulator_only():
            result, info = _conv.run_segment(model, state, kernel.segment)
        assert info['executed'] == 'simulator'
        assert info['kernel_module'] == ops.label(kernel.segment, 'kernel')
        assert model.cache((_conv.__name__, kernel.segment, 1), lambda: None) is kernel
        return result

    for change, matrix, rhs, active in _rounds(nenv, pattern, 1):
        _, answer = _reference(matrix, rhs)
        snapshots = [dict(M=mass, b=force[:, 0], dense={'qacc_smooth': value[:, 0]})
                     for mass, force, value in zip(matrix, rhs, answer, strict=True)]
        data = data.replace(M=matrix[:, rows, cols].copy(), qfrc_smooth=rhs[:, :, 0].copy())
        for state, mass, force in zip(states, data.M, data.qfrc_smooth, strict=True):
            state.M[:] = mass
            state.qfrc_smooth[:] = force
            mujoco.mj_factorM(mjm, state)
        case = runner.Case(segments.get('solve_m'), 'solve_m', 'pendula', 'pendula.xml', None, nenv, 996, 0, 1,
                           mjm, mjm, states, snapshots, {})
        factored = run(data, kernels[0])
        _testing.assert_kernel_fields('factor_m', 'pendula',
                                      {name: getattr(factored, name) for name in kernels[0].writes},
                                      {name: np.stack([getattr(state, name) for state in states]).astype(np.float32)
                                       for name in kernels[0].writes})
        data = run(factored, kernels[1])
        checks = runner.compare(case, {'qacc_smooth': data.qacc_smooth}, table, 'kernel', np.float32)
        assert {check.field for check in checks} == {'qacc_smooth', 'solve_m_residual'}
        assert all(check.ok for check in checks), [check.line() for check in checks]
        peak = max(peak, next(check.err for check in checks if check.field == 'solve_m_residual'))
        outputs = data.qLD, data.qLDiagInv, data.qacc_smooth
        if change == 'base':
            baseline = tuple(field.copy() for field in outputs)
            continue
        _check_isolation((data.qLD, data.qacc_smooth), (baseline[0], baseline[2]), active, change == 'restore')
        unchanged = ~active if change != 'restore' else np.ones(nenv, dtype=bool)
        np.testing.assert_array_equal(data.qLDiagInv[unchanged], baseline[1][unchanged])
        if change != 'restore':
            factors, inverse = data.qLD.copy(), data.qLDiagInv.copy()
            factors[-1], inverse[-1] = baseline[0][-1], baseline[1][-1]
            stale = run(factored.replace(qLD=factors, qLDiagInv=inverse), kernels[1])
            bad = runner.compare(case, {'qacc_smooth': stale.qacc_smooth}, table, 'kernel', np.float32)
            assert not next(check for check in bad if check.field == 'solve_m_residual').ok
    record_property('max_solve_m_residual', peak)
