"""Freeze rectangular Jacobians and replay the two unweighted products of the matrix-vector kernel."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.support import compiled
from tests.primitives.test_matvec import compare, fixture

MODULE = 'tests.primitives.test_jacobian_products_replay'


def freeze(path, nenv, rows, dofs, seed):
    if nenv < 1 or rows < 1 or dofs < 3 or rows == dofs:
        raise ValueError('expected a positive batch of rectangular matrices with at least three columns')
    rng = np.random.default_rng(seed)
    jac = np.zeros((nenv, rows, dofs), np.float32)
    for env, matrix in enumerate(jac):
        matrix[:, [env % dofs, (env + 1) % dofs]] = rng.uniform(-2, 2, (rows, 2))
    direction = rng.normal(size=(nenv, dofs, 1)).astype(np.float32)
    force = rng.normal(size=(nenv, rows, 1)).astype(np.float32)
    packet = dict(efc_J=jac, p=direction, f=force)
    for field, matrices, vectors in [('jv', jac, direction), ('jtf', jac.swapaxes(1, 2), force)]:
        pairs = list(zip(matrices.astype(np.float64), vectors.astype(np.float64), strict=True))
        packet[field] = np.stack([matrix @ vector for matrix, vector in pairs])
        packet[field + '_scale'] = np.stack([abs(matrix) @ abs(vector) for matrix, vector in pairs])
    np.savez(path, **packet)


def simulate(jac, direction, force, backend):
    import nki

    from neuron_sim.primitives import matvec as _matvec
    from tests.support import kernel_contract_checks as _testing

    nenv, rows, dofs = jac.shape
    group = (nenv + 127) // 128
    env = np.arange(128 * group).reshape(128, group) % nenv
    kernel = _matvec.build(fixture(dofs, rows), group, cache_transpose=False)
    auxiliary = tuple(np.zeros(shape, dtype) for shape, dtype in zip(kernel.shapes[3:], kernel.dtypes[3:], strict=True))
    ports = (jac[env], direction[env], force[env], *auxiliary)
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*ports)
    else:
        compiler = compiled.namespace()
        with TemporaryDirectory() as directory:
            neff, outputs = compiler['compile_trn2'](kernel.function, *ports, artifacts_dir=directory,
                                                      simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
    return {field: output.reshape(-1, *output.shape[2:])[:nenv]
            for field, output in zip(kernel.output_names, outputs, strict=True) if field in ('jv', 'jtf')}


def replay(path, backend):
    with np.load(path, allow_pickle=False) as packet:
        outputs = simulate(packet['efc_J'], packet['p'], packet['f'], backend)
        for field in ('jv', 'jtf'):
            expected = packet[field], packet[field + '_scale']
            try:
                compare((outputs[field],), (expected,))
            except AssertionError as cause:
                raise AssertionError(f'{backend} {field} mismatch') from cause


def run_replay(path, backend='both'):
    code = ('import sys; from pathlib import Path; '
            f'from {MODULE} import replay; '
            "[replay(Path(sys.argv[1]), selected) for selected in "
            "(('nki', 'compiled') if sys.argv[2] == 'both' else (sys.argv[2],))]")
    return subprocess.run([sys.executable, '-c', code, str(path), backend],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=False)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv,rows,dofs', [(1, 3, 5), (7, 7, 4), (129, 5, 9)])
def test_frozen_replay(tmp_path, nenv, rows, dofs):
    path = tmp_path / 'products.npz'
    freeze(path, nenv, rows, dofs, seed=72 + nenv)
    result = run_replay(path)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
@pytest.mark.parametrize('fault,field', [('shift_column', 'jv'), ('swap_forces', 'jtf')])
def test_changed_input(tmp_path, fault, field, backend):
    path = tmp_path / 'products.npz'
    freeze(path, 7, 7, 4, seed=79)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if fault == 'shift_column':
        matrix = changed['efc_J'][0]
        assert matrix[:, 1].any() and not matrix[:, 2].any()
        matrix[:, [1, 2]] = matrix[:, [2, 1]]
    else:
        changed['f'][[0, 1]] = changed['f'][[1, 0]]
    corrupted = tmp_path / 'changed.npz'
    np.savez(corrupted, **changed)
    result = run_replay(corrupted, backend)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f'AssertionError: {backend} {field} mismatch' in result.stderr, result.stderr
