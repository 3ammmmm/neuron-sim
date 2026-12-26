"""Recover material strain from changes in six squared segment lengths.

Check the NKI material strain against six independent segment lengths.
Replay scheduled trn2 strain instructions with independent runtime tiles.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.primitives.vector_math.reference import rotate
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _from_lengths(gradient):
    segments = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                         [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=gradient.dtype)
    moved = np.einsum('...ij,sj->...si', gradient, segments)
    change = np.sum(moved**2, axis=-1) - np.sum(segments**2, axis=-1)
    strain = np.empty_like(gradient)
    axes = np.arange(3)
    strain[..., axes, axes] = change[..., :3] / 2
    for index, (first, second) in enumerate(((0, 1), (0, 2), (1, 2)), start=3):
        coupling = (change[..., index] - change[..., first] - change[..., second]) / 4
        strain[..., first, second] = strain[..., second, first] = coupling
    return strain


def _close(actual, expected):
    eps = np.finfo(actual.dtype).eps
    np.testing.assert_allclose(actual, expected, atol=32 * eps, rtol=32 * eps)


@pytest.mark.parametrize('mapping, expected', [
    (np.eye(3), np.zeros((3, 3))),
    ([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.zeros((3, 3))),
    (np.diag([2, 1, 1]), np.diag([1.5, 0, 0])),
    (np.diag([0.5, 2, 3]), np.diag([-0.375, 1.5, 4])),
    ([[1, -0.5, 0], [0, 1, 0], [0, 0, 1]], [[0, -0.25, 0], [-0.25, 0.125, 0], [0, 0, 0]]),
    (np.diag([1, 0, 2]), np.diag([0, -0.5, 1.5])),
    ([[1, 2, -1], [0, 0, 0], [0, 0, 0]], [[0, 1, -0.5], [1, 1.5, -1], [-0.5, -1, 0]]),
    (np.zeros((3, 3)), np.diag([-0.5, -0.5, -0.5])),
], ids=['identity', 'rotation', 'axial', 'anisotropic', 'shear', 'rank_two', 'rank_one', 'collapse'])
def test_reference_analytic(dtype, mapping, expected):
    gradient = np.array([[mapping]], dtype=dtype)
    result = fem_green_strain(gradient, np.array([[True]]))
    assert result.shape == gradient.shape and result.dtype == dtype
    np.testing.assert_array_equal(result[0, 0], expected)
    np.testing.assert_array_equal(result, _from_lengths(gradient))


def test_reference_environment_and_element_isolation(dtype):
    gradient = np.arange(7 * 4 * 9, dtype=dtype).reshape(7, 4, 3, 3) / 128 - 1
    valid = np.indices((7, 4)).sum(axis=0) % 3 != 0
    gradient[~valid] = np.inf
    gradient.setflags(write=False)
    with np.errstate(all='raise'):
        result = fem_green_strain(gradient, valid)
    assert result.shape == gradient.shape and result.dtype == dtype
    np.testing.assert_array_equal(result[~valid], 0)
    np.testing.assert_array_equal(result[valid], _from_lengths(gradient[valid]))
    np.testing.assert_array_equal(result, result.swapaxes(-1, -2))


def test_reference_superposed_rotations(dtype):
    samples = np.random.default_rng(606).standard_normal((129, 4), dtype=dtype)
    quats = samples / np.linalg.norm(samples, axis=-1, keepdims=True)
    base = np.array([[[1.2, -0.3, 0.6], [0.2, 0.8, -0.1], [0, 0.4, 1.1]],
                     np.eye(3), np.zeros((3, 3))], dtype=dtype)
    valid = np.array([True, True, False])
    columns = rotate(base.swapaxes(-1, -2), quats[:, None, None, :])
    gradient = columns.swapaxes(-1, -2)
    result = fem_green_strain(gradient, valid)
    assert result.shape == gradient.shape and result.dtype == dtype
    np.testing.assert_array_equal(result[:, ~valid], 0)
    np.testing.assert_array_equal(result, result.swapaxes(-1, -2))
    _close(result[:, valid], _from_lengths(gradient[:, valid]))
    reference = _from_lengths(base[valid])
    _close(result[:, valid], np.broadcast_to(reference, result[:, valid].shape))


def _check(result, gradient, valid, *, exact):
    assert result.shape == gradient.shape and result.dtype == np.float32
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, result.swapaxes(-1, -2))
    mask = np.broadcast_to(valid, gradient.shape[:-2])
    np.testing.assert_array_equal(result[~mask], 0)
    compare = np.testing.assert_array_equal if exact else _close
    compare(result[mask], _from_lengths(gradient[mask]))
    compare(result, numpy_ref(gradient, valid))


def _run(gradient, valid, *, G=1, exact=True):
    from neuron_sim.fem.core.fem_green_strain import kernel
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only(), np.errstate(all='raise'):
        result = kernel.fem_green_strain(gradient, valid, G=G)
    _check(result, gradient, valid, exact=exact)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('mapping', [
    np.eye(3),
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    np.diag([2, 1, 1]),
    np.diag([0.5, 2, 3]),
    [[1, -0.5, 0], [0, 1, 0], [0, 0, 1]],
    np.diag([1, 0, 2]),
    [[1, 2, -1], [0, 0, 0], [0, 0, 0]],
    np.zeros((3, 3)),
], ids=['identity', 'rotation', 'axial', 'anisotropic', 'shear', 'rank_two', 'rank_one', 'collapse'])
def test_kernel_analytic(mapping):
    _run(np.array([[mapping]], np.float32), True)


@pytest.mark.simulator
def test_mixed_tetrahedra():
    shear = [[1, -0.5, 0.25], [0, 1, 0], [0, 0, 1]]
    gradient = np.array([[np.eye(3), np.diag([0.5, 2, 3]), shear, np.zeros((3, 3)), np.zeros((3, 3))]], np.float32)
    result = _run(gradient, [True, True, True, True, False])
    np.testing.assert_array_equal(result[0, 3], -0.5 * np.eye(3))
    np.testing.assert_array_equal(result[0, 4], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, G', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_kernel_environment_and_element_isolation(nenv, G):
    indices = np.arange(nenv * 4 * 9, dtype=np.float32).reshape(nenv, 4, 3, 3)
    gradient = (indices % 1021) / 128 - 1
    valid = np.indices((nenv, 4)).sum(axis=0) % 3 != 0
    gradient[~valid] = [np.inf, np.nan, np.finfo(np.float32).max]
    gradient.flags.writeable = False
    _run(gradient, valid, G=G)


def _rotations():
    samples = np.random.default_rng(606).standard_normal((129, 4), dtype=np.float32)
    quats = samples / np.linalg.norm(samples, axis=-1, keepdims=True)
    base = np.array([[[1.2, -0.3, 0.6], [0.2, 0.8, -0.1], [0, 0.4, 1.1]],
                     np.eye(3), np.zeros((3, 3)), np.eye(3)], np.float32)
    columns = rotate(base.swapaxes(-1, -2), quats[:, None, None, :])
    return base, columns.swapaxes(-1, -2), np.array([True, True, True, False])


@pytest.mark.simulator
def test_kernel_superposed_rotations():
    base, gradient, valid = _rotations()
    result = _run(gradient, valid, exact=False)
    _close(result[:, valid], np.broadcast_to(_from_lengths(base[valid]), result[:, valid].shape))


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.fem.core.fem_green_strain import kernel

    _, gradient, valid = _rotations()
    program = kernel.build(G=2, rows=4)
    packed = np.zeros(program.shapes[0], np.float32)
    flags = np.zeros(program.shapes[1], np.int32)
    packed.reshape(-1, 4, 3, 3)[:129] = gradient
    flags.reshape(-1, 4)[:129] = valid
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, result = compile_trn2(program.function, packed, flags, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _check(result.reshape(-1, 4, 3, 3)[:129], gradient, valid, exact=False)
    np.testing.assert_array_equal(result.reshape(-1, 4, 9)[129:], 0)


def _mixed(nenv):
    shear = [[1, -0.5, 0.25], [0, 1, 0.75], [0, 0, 1]]
    elements = np.array([shear, np.diag([0.5, 2, 3]), np.zeros((3, 3)), np.diag([3, 1, 2])], np.float32)
    gradient = np.repeat(elements[None], nenv, axis=0)
    gradient[:, 0, 0, 0] += np.arange(nenv, dtype=np.float32) / 256
    valid = np.tile([True, True, True, False], (nenv, 1))
    return gradient, valid


def _batches(leaf, gradient, valid):
    nenv = len(gradient)
    data = SimpleNamespace(nenv=nenv, gradient=gradient.reshape(nenv, 4, 9), valid=valid[..., None])
    for batch, (packed, flags) in enumerate(leaf.batches(data)):
        indices = batch * 128 + np.arange(128)
        indices[indices >= nenv] = 0
        np.testing.assert_array_equal(packed, data.gradient[indices, None], strict=True)
        np.testing.assert_array_equal(flags, data.valid[indices, None].astype(np.int32), strict=True)
        yield packed, flags


def _checked_tile(output, packed, flags):
    assert output.shape == (128, 1, 4, 9)
    strain = output.reshape(128, 4, 3, 3)
    _check(strain, packed.reshape(strain.shape), flags.reshape(128, 4).astype(bool), exact=True)
    return strain


@pytest.fixture(scope='module')
def launch(tmp_path_factory):
    from nki import _config

    from neuron_sim.fem.core.fem_green_strain import kernel

    compiler = compiled.namespace()
    leaf = kernel.build(G=1, rows=4)
    assert (leaf.reads, leaf.writes) == (('gradient', 'valid'), ('strain',))
    folder = tmp_path_factory.mktemp('green_strain')
    inputs = next(_batches(leaf, *_mixed(7)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](leaf.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    resources(folder)
    _checked_tile(first, *inputs)

    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    output = work / 'value_output_0-birsim.npy'
    command = [driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
               '--enable-check-outputs=false', f'--program-dir={folder}',
               f'--act-root-json={(work / "act_info.json").resolve()}']

    def run(gradient, valid):
        tiles = []
        for ports in _batches(leaf, gradient, valid):
            for name, array in zip(leaf.reads, ports, strict=True):
                np.save(work / f'{name}.npy', array)
            output.unlink()
            subprocess.run(command, cwd=work, check=True)
            tiles.append(_checked_tile(np.load(output), *ports))
        assert len(tiles) == (len(gradient) + 127) // 128
        return np.concatenate(tiles)[:len(gradient)]

    return run


@pytest.fixture(scope='module', params=[1, 7, 129])
def mixed(request, launch):
    gradient, valid = _mixed(request.param)
    return gradient, valid, launch(gradient, valid)


@pytest.mark.compiled
def test_mixed_components(mixed):
    _, _, strain = mixed
    np.testing.assert_array_equal(strain[0, 0, [0, 0, 1], [1, 2, 2]], [-0.25, 0.125, 0.3125])
    np.testing.assert_array_equal(strain[0, 1], np.diag([-0.375, 1.5, 4]))
    np.testing.assert_array_equal(strain[:, 2], np.broadcast_to(-0.5 * np.eye(3), strain[:, 2].shape))
    np.testing.assert_array_equal(strain[:, 3], 0)


@pytest.mark.compiled
def test_neighbor_swap(mixed, launch):
    gradient, valid, before = mixed
    order = [1, 0, 2, 3]
    after = launch(gradient[:, order], valid)
    np.testing.assert_array_equal(after, before[:, order])


@pytest.mark.compiled
def test_validity_only(mixed, launch):
    gradient, valid, before = mixed
    changed = valid.copy()
    changed[::2, 2:] = [False, True]
    after = launch(gradient, changed)
    np.testing.assert_array_equal(after[valid == changed], before[valid == changed])
    np.testing.assert_array_equal(after[::2, 2], 0)
    assert np.all(np.any(after[::2, 3] != 0, axis=(-2, -1)))


@pytest.mark.compiled
def test_last_environment(mixed, launch):
    gradient, valid, before = mixed
    changed = gradient.copy()
    changed[-1, 0, 2, 0] = -2
    after = launch(changed, valid)
    np.testing.assert_array_equal(after[:-1], before[:-1])
    np.testing.assert_array_equal(after[-1, 1:], before[-1, 1:])
    assert not np.array_equal(after[-1, 0], before[-1, 0])
