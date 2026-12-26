"""Freeze reference factors and replay the Cholesky kernel from the original matrix and RHS only."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.primitives.test_chol import close, compile_and_simulate
from tests.primitives.test_chol import check_residual, spd_inputs

MODULE = 'tests.primitives.test_small_cholesky_replay'


def freeze(path, size, nenv, nrhs, seed):
    from neuron_sim.primitives.chol import reference as numpy_ref

    matrix, rhs = spd_inputs(size, nrhs, nenv, seed)
    lower, failed = numpy_ref.factor(matrix)
    assert not failed.any()
    np.savez(path, matrix=matrix, rhs=rhs, lower=lower, failed=failed, solution=numpy_ref.solve(lower, rhs))


def simulate(matrix, rhs, backend):
    import nki

    from neuron_sim.primitives.chol import kernel as _chol
    from tests.support import kernel_contract_checks as _testing

    nenv, size, _ = matrix.shape
    assert rhs.shape[:2] == (nenv, size)
    group = (nenv + 127) // 128
    rows = np.arange(128 * group).reshape(128, group) % nenv
    ports = matrix[rows], rhs[rows]
    kernel = _chol.build(G=group, nv=size, nrhs=rhs.shape[-1])
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*ports)
    else:
        with TemporaryDirectory() as artifacts:
            outputs = compile_and_simulate(kernel, *ports, artifacts)
    lower, flags, solution = outputs
    assert flags.dtype == np.int32
    return (lower.reshape(-1, size, size)[:nenv], flags.reshape(-1)[:nenv],
            solution.reshape(-1, size, rhs.shape[-1])[:nenv])


def replay(path, backend):
    with np.load(path, allow_pickle=False) as packet:
        matrix, rhs = packet['matrix'], packet['rhs']
        lower, flags, solution = simulate(matrix, rhs, backend)
        np.testing.assert_array_equal(flags, packet['failed'])
        np.testing.assert_array_equal(np.triu(lower, 1), 0)
        for field, actual in [('lower', lower), ('solution', solution)]:
            try:
                close(actual, packet[field])
            except AssertionError as error:
                raise AssertionError(f'{backend} {field} mismatch: {error}') from error
        check_residual(matrix, solution, rhs, 'kernel')


def run_replay(path, *options):
    code = ('import sys; from pathlib import Path; '
            f'from {MODULE} import replay; '
            "backend = dict(zip(sys.argv[2::2], sys.argv[3::2])).get('--backend', 'both'); "
            "[replay(Path(sys.argv[1]), selected) for selected in "
            "(('nki', 'compiled') if backend == 'both' else (backend,))]")
    return subprocess.run([sys.executable, '-c', code, str(path), *options],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=False)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('size,nenv,nrhs', [(6, 1, 1), (6, 7, 2), (27, 129, 3)])
def test_frozen_replay(tmp_path, size, nenv, nrhs):
    path = tmp_path / 'original.npz'
    freeze(path, size, nenv, nrhs, seed=51 + size)
    result = run_replay(path)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
@pytest.mark.parametrize('field', ['lower', 'solution'])
def test_changed_input(tmp_path, field, backend):
    path = tmp_path / 'original.npz'
    freeze(path, 6, 7, 2, seed=57)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if field == 'solution':
        changed['rhs'][[0, 1]] = changed['rhs'][[1, 0]]
    else:
        matrix = changed['matrix'][0]
        row, col = np.unravel_index(np.abs(np.tril(matrix, -1)).argmax(), matrix.shape)
        assert row > col and matrix[row, col] != 0
        matrix[row, col] = matrix[col, row] = 0
    corrupted = tmp_path / 'changed.npz'
    np.savez(corrupted, **changed)
    result = run_replay(corrupted, '--backend', backend)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f'AssertionError: {backend} {field} mismatch: solve_m_residual:' in result.stderr, result.stderr
