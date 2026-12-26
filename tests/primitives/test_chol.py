"""Independent NumPy LAPACK and analytic checks of the Cholesky primitives, then the kernel against the reference.

References: numpy.linalg.cholesky/solve; standard right-looking Cholesky.
All approximate checks use the measured solve_m_residual tolerance,
including matrix/factor comparisons: this public helper has no segment of its own.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.primitives.chol import reference as numpy_ref
from neuron_sim.primitives.chol.reference import factor, solve
from neuron_sim.primitives.chol.static import MIN_DIAGONAL
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.fixtures import assert_fields

RESIDUAL_ENTRY = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments'][
    'solve_m']['*']['solve_m_residual']


def _residual_tolerance(size, table_value):
    return max(table_value, 4 * size * float(np.finfo(np.float32).eps))


def check_residual(matrix, solution, rhs, level):
    from tests.support.mujoco_reference import metrics

    errors = [metrics.backward_error(matrix, solution[..., column], rhs[..., column])
              for column in range(rhs.shape[-1])]
    error = np.max(errors) / RESIDUAL_ENTRY['floor']
    tolerance = _residual_tolerance(matrix.shape[-1], RESIDUAL_ENTRY[level])
    assert error <= tolerance, (matrix.shape[-1], error, tolerance)
    return error


def spd_inputs(size, count, nenv, seed):
    rng = np.random.default_rng(seed)
    sample = rng.normal(size=(nenv, size, size)).astype('f') / np.float32(np.sqrt(size))
    matrix = sample @ sample.swapaxes(-1, -2) + 2 * np.eye(size, dtype='f')
    rhs = rng.normal(size=(nenv, size, count)).astype('f')
    return matrix, rhs


def large_inputs(size, seed):
    """Include an SPD arrowhead whose many small Schur and RHS updates accumulate roundoff."""
    matrix, rhs = spd_inputs(size, 3, 128, seed)
    edge = np.random.default_rng(seed).uniform(2e-4, 2.4e-4, size - 1)
    matrix[-1] = np.eye(size, dtype='f')
    matrix[-1, -1, -1] = 1.0625
    matrix[-1, -1, :-1] = matrix[-1, :-1, -1] = edge
    rhs[-1] = matrix[-1, :, -1:] * np.array([0.25, -0.125, 0], dtype='f')
    rhs[-1, :-1] *= -1
    return matrix, rhs


def report_worst(size, errors, level):
    seed = int(np.argmax(errors))
    table = RESIDUAL_ENTRY[level]
    _residual_tolerance(size, table)
    return seed


def _assert_close(actual, expected):
    assert_fields(
        {"solve_m_residual": actual}, {"solve_m_residual": expected},
        "solve_m", dtype=actual.dtype,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 5])
@pytest.mark.parametrize("size", [1, 6, 27, 48])
def test_random_spd(size, nenv, dtype):
    rng = np.random.default_rng(700 + size + nenv)
    sample = rng.normal(size=(nenv, size, size)).astype(dtype) / dtype(np.sqrt(size))
    matrix = sample @ sample.swapaxes(1, 2) + np.eye(size, dtype=dtype)
    original = matrix.copy()
    lower, failed = factor(matrix)
    assert lower.dtype == dtype
    assert failed.shape == (nenv,) and failed.dtype == np.bool_
    np.testing.assert_array_equal(failed, False)
    np.testing.assert_array_equal(np.triu(lower, 1), 0)
    np.testing.assert_array_equal(matrix, original)
    _assert_close(lower, np.linalg.cholesky(matrix))
    _assert_close(lower @ lower.swapaxes(1, 2), matrix)
    saved_lower = lower.copy()
    for shape in ((nenv, size), (nenv, size, 3)):
        rhs = rng.normal(size=shape).astype(dtype)
        original_rhs = rhs.copy()
        result = solve(lower, rhs)
        assert result.shape == rhs.shape and result.dtype == dtype
        rhs_matrix = rhs[:, :, None] if rhs.ndim == 2 else rhs
        reference = np.linalg.solve(matrix, rhs_matrix)
        _assert_close(result, reference[:, :, 0] if rhs.ndim == 2 else reference)
        result_matrix = result[:, :, None] if rhs.ndim == 2 else result
        if dtype == np.float32:
            check_residual(original, result_matrix, rhs_matrix, 'float32')
        else:
            _assert_close(matrix @ result_matrix, rhs_matrix)
        np.testing.assert_array_equal(rhs, original_rhs)
        np.testing.assert_array_equal(lower, saved_lower)


@pytest.mark.parametrize('size', [48, 60])
def test_reference_large_solve_residual(size):
    errors = []
    for seed in range(8):
        matrix, rhs = large_inputs(size, seed)
        lower, failed = factor(matrix)
        np.testing.assert_array_equal(failed, False)
        _assert_close(lower, np.linalg.cholesky(matrix))
        solution = solve(lower, rhs)
        _assert_close(solution, np.linalg.solve(matrix, rhs))
        errors.append(check_residual(matrix, solution, rhs, 'float32'))
    report_worst(size, errors, 'float32')


@pytest.mark.parametrize("nenv", [1, 5])
def test_ill_conditioned_float64(nenv):
    rng = np.random.default_rng(981)
    size = 27
    basis, _ = np.linalg.qr(rng.normal(size=(nenv, size, size)))
    spectrum = np.geomspace(1e-8, 1, size)
    matrix = (basis * spectrum) @ basis.swapaxes(1, 2)
    lower, failed = factor(matrix)
    np.testing.assert_array_equal(failed, False)
    _assert_close(lower @ lower.swapaxes(1, 2), matrix)
    rhs = matrix @ rng.normal(size=(nenv, size, 2))
    result = solve(lower, rhs)
    _assert_close(matrix @ result, rhs)
    independent_rhs = rng.normal(size=(nenv, size, 2))
    independent_result = solve(lower, independent_rhs)
    residual = matrix @ independent_result - independent_rhs
    scale = (
        np.linalg.norm(matrix, ord=np.inf, axis=(1, 2))[:, None, None]
        * np.max(np.abs(independent_result), axis=1, keepdims=True)
        + np.max(np.abs(independent_rhs), axis=1, keepdims=True)
    )
    _assert_close(residual / scale, np.zeros_like(residual))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nonpositive_pivots_are_flagged_per_environment(dtype):
    matrix = np.broadcast_to(np.eye(3, dtype=dtype), (5, 3, 3)).copy()
    matrix[1, 0, 0] = -1
    matrix[2, 1, 1] = 0
    matrix[3, :2, :2] = [[1, 2], [2, 1]]
    matrix[4, 2, 2] = dtype(MIN_DIAGONAL) / 4
    with np.errstate(all="raise"):
        lower, failed = factor(matrix)
    assert_fields({"failed": failed}, {"failed": np.array([False, True, True, True, False])}, "solve_m")
    assert np.all(np.isfinite(lower)) and np.all(np.diagonal(lower, axis1=1, axis2=2) > 0)
    _assert_close(lower[1, 0, 0:1], np.array([np.sqrt(dtype(MIN_DIAGONAL))], dtype=dtype))
    _assert_close(lower[2, 1, 1:2], np.array([np.sqrt(dtype(MIN_DIAGONAL))], dtype=dtype))
    np.testing.assert_array_equal(lower[4, 2, 2], np.sqrt(matrix[4, 2, 2]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_solve_independent_triangular_factor(dtype):
    lower = np.array([[[2, 0, 0], [-1, 3, 0], [4, 2, 1]]], dtype=dtype)
    rhs = np.array([[[1, 2], [3, -1], [2, 4]]], dtype=dtype)
    reference = np.linalg.solve(lower @ lower.swapaxes(1, 2), rhs)
    _assert_close(solve(lower, rhs), reference)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,size", [(1, 0), (5, 0), (0, 6)])
def test_empty_axes(nenv, size, dtype):
    matrix = np.empty((nenv, size, size), dtype=dtype)
    lower, failed = factor(matrix)
    assert lower.shape == matrix.shape and lower.dtype == dtype
    np.testing.assert_array_equal(failed, np.zeros(nenv, dtype=bool))
    for shape in ((nenv, size), (nenv, size, 2)):
        result = solve(lower, np.empty(shape, dtype=dtype))
        assert result.shape == shape and result.dtype == dtype


def inputs(size, count=3, group=1, seed=None):
    matrix, rhs = spd_inputs(size, count, 128 * group, 121 + size if seed is None else seed)
    return matrix.reshape(128, group, size, size), rhs.reshape(128, group, size, count)


def close(got, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields('solve_m', '*', {'solve_m_residual': got}, {'solve_m_residual': expected})


def compile_and_simulate(kernel, matrix, rhs, tmp_path):
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, matrix, rhs, artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert neff and Path(neff).stat().st_size > 0
    return outputs


def verify(outputs, matrix, rhs):
    size = matrix.shape[-1]
    matrix = matrix.reshape(-1, size, size)
    rhs = rhs.reshape(-1, size, rhs.shape[-1])
    lower, flags, solution = outputs
    lower, solution = lower.reshape(matrix.shape), solution.reshape(rhs.shape)
    expected, failed = numpy_ref.factor(matrix)
    answer = numpy_ref.solve(expected, rhs)
    assert flags.dtype == np.int32
    np.testing.assert_array_equal(flags.ravel(), failed)
    np.testing.assert_array_equal(np.triu(lower, 1), 0)
    close(lower, expected)
    close(solution, answer)
    original = np.tril(matrix) + np.tril(matrix, -1).swapaxes(-1, -2)
    error = check_residual(original[~failed], solution[~failed], rhs[~failed], 'kernel')
    return error


def trace_kernel(size):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(1)
    matrix = cx.temp(size, size)
    ends = []
    _chol.emit_factor(cx, matrix, after_column=lambda col, work: ends.append(len(cx.ops)))
    blocks = tuple(tuple(cx.ops[start:end]) for start, end in zip([0, *ends[:-1]], ends, strict=True))
    shapes = tuple(cx.shapes)

    @nki.jit
    def trace(data):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        history = nl.ndarray((128, size, size, size), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=slots[0], src=data)
        for column, block in enumerate(blocks):
            _chol.execute_ops(slots, block)
            nisa.dma_copy(dst=history[:, column:column + 1, :, :], src=slots[0])
        return history

    return trace


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 6, 27, 48])
def test_columns_and_solve(size):
    import nki

    from neuron_sim.primitives.chol import kernel as _chol
    from tests.support import kernel_contract_checks as _testing

    matrix, rhs = inputs(size)
    kernel = _chol.build(nv=size, nrhs=3)
    with _testing.simulator_only():
        trace = nki.simulate(trace_kernel(size))(matrix)
        outputs = nki.simulate(kernel.function)(matrix, rhs)
    work = matrix[:, 0].copy()
    lower, _ = numpy_ref.factor(work)
    for column in range(size):
        tail = lower[:, column + 1:, column]
        work[:, column:, column] = lower[:, column:, column]
        work[:, column, column + 1:] = 0
        work[:, column + 1:, column + 1:] -= tail[:, :, None] * tail[:, None, :]
        close(trace[:, column], work)
    verify(outputs, matrix, rhs)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('size', [48, 60])
def test_kernel_large_solve_residual(size, tmp_path):
    import nki

    from neuron_sim.primitives.chol import kernel as _chol
    from tests.support import kernel_contract_checks as _testing

    errors = []
    kernel = _chol.build(nv=size, nrhs=3)
    run = nki.simulate(kernel.function)
    for seed in range(8):
        matrix, rhs = large_inputs(size, seed)
        matrix, rhs = matrix[:, None], rhs[:, None]
        with _testing.simulator_only():
            outputs = run(matrix, rhs)
        np.testing.assert_array_equal(outputs[1], 0)
        errors.append(verify(outputs, matrix, rhs))
    worst_seed = report_worst(size, errors, 'kernel')
    matrix, rhs = large_inputs(size, worst_seed)
    matrix, rhs = matrix[:, None], rhs[:, None]
    outputs = compile_and_simulate(kernel, matrix, rhs, tmp_path)
    np.testing.assert_array_equal(outputs[1], 0)
    verify(outputs, matrix, rhs)


@pytest.mark.simulator
def test_solve_resident_subviews():
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    size, count, group = 6, 3, 2
    cx = _conv.Context(group)
    factor_slot = cx.temp(size + 1, size + 1)
    diag_slot = cx.temp(size, 1)
    rhs_slot = cx.temp(size + 1, count + 1)
    _chol.emit_solve(cx, factor_slot.rows(1, size).cols(1, size), diag_slot,
                     rhs_slot.rows(1, size).cols(1, count))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def solve_only(factor, diagonal, rhs):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=factor)
        nisa.dma_copy(dst=slots[1], src=diagonal)
        nisa.dma_copy(dst=slots[2], src=rhs)
        _chol.execute_ops(slots, ops)
        output = nl.ndarray(rhs.shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[2])
        return output

    matrix, rhs = inputs(size, count, group)
    lower, _ = numpy_ref.factor(matrix.reshape(-1, size, size))
    expected = numpy_ref.solve(lower, rhs.reshape(-1, size, count)).reshape(rhs.shape)
    padded_factor = np.full(shapes[0], np.nan, 'f')
    padded_factor[:, :, 1:, 1:] = lower.reshape(matrix.shape)
    padded_rhs = np.full(shapes[2], -17., 'f')
    padded_rhs[:, :, 1:, 1:] = rhs
    inverse = np.ascontiguousarray(1 / lower.diagonal(axis1=1, axis2=2)).reshape(shapes[1])
    with _testing.simulator_only():
        output = nki.simulate(solve_only)(padded_factor, inverse, padded_rhs)
    np.testing.assert_array_equal(output[:, :, 0], -17.)
    np.testing.assert_array_equal(output[:, :, :, 0], -17.)
    close(output[:, :, 1:, 1:], expected)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_padding(nenv):
    import nki

    from neuron_sim.primitives.chol import kernel as _chol

    matrix, rhs = inputs(6, 1, 4)
    padded_matrix, padded_rhs = inputs(6, 1, 4, seed=737)
    padded_matrix.reshape(-1, 6, 6)[:nenv] = matrix.reshape(-1, 6, 6)[:nenv]
    padded_rhs.reshape(-1, 6, 1)[:nenv] = rhs.reshape(-1, 6, 1)[:nenv]
    run = nki.simulate(_chol.build(nv=6, G=4).function)
    outputs = run(matrix, rhs)
    verify(outputs, matrix, rhs)
    for normal, changed in zip(outputs, run(padded_matrix, padded_rhs), strict=True):
        np.testing.assert_array_equal(normal.reshape(512, -1)[:nenv], changed.reshape(512, -1)[:nenv])


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_mixed_pivots(compiled, tmp_path):
    import nki

    from neuron_sim.primitives.chol import kernel as _chol

    size = 27
    matrix, rhs = inputs(size, 2)
    matrix[:4, 0] = np.eye(size, dtype='f')
    matrix[0, 0, 0, 0] = 0
    matrix[1, 0, -1, -1] = -1
    matrix[2, 0, 1, 0] = 2
    matrix[3, 0, -1, -1] = 1e-20
    rhs[:4] *= np.float32(1e-20)
    matrix[:, :, *np.triu_indices(size, 1)] = np.nan
    kernel = _chol.build(nv=size, nrhs=2)
    if compiled:
        outputs = compile_and_simulate(kernel, matrix, rhs, tmp_path)
    else:
        outputs = nki.simulate(kernel.function)(matrix, rhs)
    verify(outputs, matrix, rhs)
    np.testing.assert_allclose(outputs[0][:4, 0, -1, -1], [1, np.sqrt(1e-15), 1, 1e-10], rtol=5e-7, atol=0)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(group):
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity('_chol', 'humanoid', group) > 0
    for size in (1, 6, 27, 48, 80):
        kernel = _chol.build(G=group, nv=size, nrhs=3)
        assert kernel.instructions == dict(Tensor=0, Vector=28*size-7, Scalar=3*size, GpSimd=size, DMA=5)
        assert kernel.sbuf_peak <= _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match=rf'nv=240, nrhs=1, G={group}: .*212984'):
        _chol.build(G=group, nv=240)
