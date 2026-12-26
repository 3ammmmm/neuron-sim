"""Exact dyadic MPM fixtures with analytic fields and a float64 reference.

The kernel cases check analytic affine gradients, slot isolation and consecutive physical launches.
The compiled cases replay the same scheduled trn2 MPM program with new runtime ports.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, gradient, previous, dt, valid):
    dtype = previous.dtype
    gradient = np.broadcast_to(np.asarray(gradient, np.float64), previous.shape)
    step = np.broadcast_to(np.asarray(dt, np.float64), (len(previous),))
    initial = previous.astype(np.float64)
    expected = initial + step[:, None, None, None] * (gradient @ initial)
    ratio = np.zeros(previous.shape[:2], np.float64)
    for column in range(3):
        next_col, last_col = (column + 1) % 3, (column + 2) % 3
        ratio += expected[..., 0, column] * expected[..., 1, next_col] * expected[..., 2, last_col]
        ratio -= expected[..., 0, column] * expected[..., 1, last_col] * expected[..., 2, next_col]
    reference = (gradient.astype(dtype), expected.astype(dtype), ratio.astype(dtype), np.asarray(valid), ratio < 0)
    for result, target in zip(actual, reference, strict=True):
        np.testing.assert_array_equal(result, target, strict=True)
    assert not np.shares_memory(previous, actual[1])
    return expected


def cell(dtype):
    corners = np.array(list(np.ndindex(2, 2, 2)), dtype=dtype)
    spacing = np.array([2, 0.5, 4], dtype=dtype)
    positions = corners * spacing + np.array([-1, 3, 2], dtype=dtype)
    fraction = np.array([[0.25, 0.5, 0.75], [0.5, 0.25, 0.5]], dtype=dtype)[:, None, :]
    factors = np.where(corners, fraction, 1 - fraction)
    derivatives = (2 * corners - 1) / spacing
    gradients = derivatives * np.roll(factors, 1, axis=-1) * np.roll(factors, 2, axis=-1)
    return positions, gradients


def affine_step(matrix, previous, dt):
    dtype = previous.dtype
    positions, gradients = cell(dtype)
    grid = positions @ matrix.swapaxes(-1, -2) + np.array([3, -4, 1], dtype=dtype)
    shape = (*previous.shape[:2], 8)
    index = np.broadcast_to(np.arange(8, dtype=np.int32), shape)
    return mpm_deformation_update(grid, index, np.broadcast_to(gradients, (*shape, 3)), previous, dt,
                                  np.ones(shape[:2], bool), np.ones(shape, bool))


@pytest.mark.parametrize('field', [
    pytest.param(np.zeros((3, 3)), id='translation'),
    pytest.param(np.diag([0, 2, 0]), id='stretch'),
    pytest.param([[0, 3, 0], [0, 0, 0], [0, 0, 0]], id='shear'),
    pytest.param([[0, -2, 1], [2, 0, -3], [-1, 3, 0]], id='angular'),
    pytest.param(np.diag([-4, 0, 0]), id='singular'),
    pytest.param(np.diag([-6, 0, 0]), id='flipped'),
    pytest.param([[1, -2, 0], [3, 0, 1], [-1, 2, 4]], id='asymmetric'),
])
def test_affine(dtype, field):
    matrix = np.array([field], dtype=dtype)
    previous = np.array([[np.eye(3), [[2, 1, 0], [0, 1, -1], [1, 0, 1]]]], dtype=dtype)
    original = previous.copy()
    actual = affine_step(matrix, previous, 0.25)
    np.testing.assert_array_equal(previous, original)
    reference_check(actual, matrix[:, None], previous, 0.25, [[True, True]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_two_steps(dtype, nenv):
    previous = np.broadcast_to(np.eye(3, dtype=dtype), (nenv, 2, 3, 3))
    first = np.zeros((nenv, 3, 3), dtype=dtype)
    first[:, 1, 2] = np.arange(1, nenv + 1)
    second = np.zeros_like(first)
    second[:, 2, 1] = -2
    step = (np.arange(nenv, dtype=dtype) % 3) / 8
    valid = np.ones((nenv, 2), bool)
    frame = affine_step(first, previous, 0.5)
    expected = reference_check(frame, first[:, None], previous, 0.5, valid)
    result = affine_step(second, frame[1], step)
    reference_check(result, second[:, None], expected.astype(dtype), step, valid)


def test_shared_repeated_and_masked_slots(dtype):
    grid = np.array([[[2, -1, 4], [0, 3, -2], [np.inf, np.nan, 1]]], dtype=dtype)
    index = np.array([[[1, 0, 1], [0, -1, 2], [99, 2, 0], [-1, 2, 9]]], np.int32)
    neighbors = np.array([[[1, 1, 1], [1, 0, 1], [1, 1, 1], [0, 0, 0]]], bool)
    gradients = np.full((*index.shape, 3), np.nan, dtype)
    gradients[0, 0] = [[1, 0, 0], [0, 0.5, 0], [0, 0, -1]]
    gradients[0, 1, 0] = [-1, 0, 2]
    gradients[0, 1, 2] = 0
    previous = np.broadcast_to(np.diag([1, -2, 1]).astype(dtype), (1, 4, 3, 3))
    with np.errstate(all='raise'):
        actual = mpm_deformation_update(grid, index, gradients, previous, 0.125,
                                        np.array([[True, True, False, True]]), neighbors)
    expected = np.zeros_like(previous)
    expected[0, 0] = [[0, 1, 0], [3, -0.5, -3], [-2, 2, 2]]
    expected[0, 1] = [[-2, 0, 4], [1, 0, -2], [-4, 0, 8]]
    reference_check(actual, expected, previous, 0.125, [[True, True, False, False]])


@pytest.mark.parametrize('width', [0, 3])
def test_no_contributing_slots(dtype, width):
    index = np.full((1, 1, width), -1, np.int32)
    previous = np.eye(3, dtype=dtype)[None, None]
    actual = mpm_deformation_update(np.empty((1, 0, 3), dtype), index, np.zeros((*index.shape, 3), dtype),
                                    previous, 1, np.ones((1, 1), bool), np.ones_like(index, bool))
    reference_check(actual, 0, previous, 1, [[False]])


@pytest.mark.parametrize('node', [-1, 1])
def test_active_out_of_range(dtype, node):
    with pytest.raises(IndexError, match='active node index'):
        mpm_deformation_update(np.ones((1, 1, 3), dtype), np.array([[[node]]], np.int32),
                               np.ones((1, 1, 1, 3), dtype), np.eye(3, dtype=dtype)[None, None],
                               1, np.ones((1, 1), bool), np.ones((1, 1, 1), bool))


READS = ('grid_velocity', 'node_index', 'weight_gradient', 'deformation_gradient', 'dt',
         'particle_valid', 'neighbor_valid')


def frame(nenv, second=False):
    env = np.arange(nenv)
    matrix = np.tile(np.array([[-6, 2, 1], [0, 1, -2], [0, 0, 1]], np.float32), (nenv, 1, 1))
    matrix[:, 0, 1] += env / 128
    if second:
        matrix = -matrix.transpose(0, 2, 1) / 2
    points = np.vstack((np.zeros(3), np.eye(3), np.ones(3))).astype(np.float32)
    grid = points @ matrix.swapaxes(-1, -2) + np.array([3, -2, 5], np.float32)
    grid[:, 4] = [np.nan, np.inf, -np.inf]
    index = np.tile(np.arange(4, dtype=np.int32), (nenv, 5, 1))
    weights = np.tile(np.vstack((-np.ones(3), np.eye(3))).astype(np.float32), (nenv, 5, 1, 1))
    particles = np.ones((nenv, 5), bool)
    neighbors = np.ones_like(index, bool)
    particles[:, 1] = second
    index[:, 2] = [1, 1, 4, -11]
    weights[:, 2, 0] = [-1, 0, 0]
    weights[:, 2, 2] = -0.
    weights[:, 2, 3] = np.nan
    neighbors[:, 2, 3] = False
    neighbors[:, 3] = second
    index[:, 3, 0] = env % 4
    index[:, 4] = [4, -1, 97, 0]
    weights[:, 4] = -0.
    previous = np.tile(np.array([[2, 1, 0], [0, 1, -1], [1, 0, 1]], np.float32), (nenv, 5, 1, 1))
    previous[:, 4, 0] *= -1
    step = np.full(nenv, .25, np.float32)
    step[1::3] = -0.
    return SimpleNamespace(nenv=nenv, grid_velocity=grid, node_index=index, weight_gradient=weights,
                           deformation_gradient=previous, dt=step, particle_valid=particles,
                           neighbor_valid=neighbors), matrix


def simulate(leaf, ports):
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        return leaf.simulate_batch(*ports)


def check(leaf, data, launch):
    from neuron_sim.runtime.conv import CAPACITY

    expected = mpm_deformation_update(*(getattr(data, name) for name in READS))
    assert leaf.reads == READS and 0 < leaf.sbuf_peak <= CAPACITY
    size = 128 * leaf.G
    batches = [launch(leaf, ports) for ports in leaf.batches(data)]
    assert len(batches) == (data.nenv + size - 1) // size
    actual = []
    for name, chunks, target in zip(leaf.writes, zip(*batches, strict=True), expected, strict=True):
        mask = target.dtype == bool
        for chunk in chunks:
            assert chunk.shape == (128, leaf.G, target.shape[1], 9 if target.ndim == 4 else 1)
            assert chunk.dtype == (np.int32 if mask else np.float32)
        physical = np.concatenate(chunks).reshape(-1, *target.shape[1:])
        result = physical[:data.nenv]
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(result[0], padding.shape), strict=True)
        if mask:
            np.testing.assert_array_equal(result, target.astype(np.int32), strict=True)
        else:
            finite = np.isfinite(target)
            np.testing.assert_array_equal(result[~finite], target[~finite], strict=True)
            error = np.zeros(target.shape, np.float64)
            ref = target[finite].astype(np.float64)
            error[finite] = np.abs(result[finite] - ref) / (1 + np.abs(ref))
            location = np.unravel_index(error.argmax(), error.shape)
            assert error.max() <= 1.9073486e-06, (name, location, error.max())
        actual.append(result)
    unchanged = ~expected[3] | (data.dt[:, None] == 0)
    np.testing.assert_array_equal(actual[1][unchanged], data.deformation_gradient[unchanged], strict=True)
    np.testing.assert_array_equal(actual[0][~expected[3]], 0.)
    return actual


def consecutive(leaf, launch, nenv):
    data, matrix = frame(nenv)
    gradient, updated, ratio, valid, flipped = check(leaf, data, launch)
    np.testing.assert_array_equal(gradient[:, 0], matrix, strict=True)
    previous = data.deformation_gradient[:, 0].astype(np.float64)
    analytic = previous + data.dt[:, None, None] * (matrix @ previous)
    np.testing.assert_array_equal(updated[:, 0], analytic.astype(np.float32), strict=True)
    np.testing.assert_array_equal(ratio[:, 0], (1 - 6 * data.dt) * (1 + data.dt) ** 2)
    np.testing.assert_array_equal(gradient[:, 2], 0.)
    np.testing.assert_array_equal(valid, np.tile([1, 0, 1, 0, 0], (nenv, 1)))
    np.testing.assert_array_equal(flipped[:, 0], data.dt != 0)
    np.testing.assert_array_equal(ratio[:, 4], -1.)
    next_data, next_matrix = frame(nenv, True)
    next_data.deformation_gradient = updated
    second = check(leaf, next_data, launch)
    np.testing.assert_array_equal(second[0][:, 1], next_matrix, strict=True)
    np.testing.assert_array_equal(second[3], np.tile([1, 1, 1, 1, 0], (nenv, 1)))
    assert not np.array_equal(second[1][0, 0], updated[0, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('group', [1, 2])
def test_consecutive(nenv, group):
    from neuron_sim.mpm.core.mpm_deformation_update.kernel import build

    consecutive(build(G=group, nnode=5, nparticle=5, nneighbor=4), simulate, nenv)


@pytest.mark.simulator
@pytest.mark.parametrize('nodes,width', [(0, 4), (5, 0)])
def test_empty(nodes, width):
    from neuron_sim.mpm.core.mpm_deformation_update.kernel import build

    data, _ = frame(7)
    data.grid_velocity = data.grid_velocity[:, :nodes]
    data.node_index = data.node_index[:, :, :width]
    data.neighbor_valid = data.neighbor_valid[:, :, :width] & False
    data.weight_gradient = data.weight_gradient[:, :, :width]
    check(build(nnode=nodes, nparticle=5, nneighbor=width), data, simulate)


def varied(nenv):
    data, _ = frame(nenv, True)
    rng = np.random.default_rng(107)
    data.grid_velocity[:, :4] = rng.normal(size=(nenv, 4, 3))
    data.weight_gradient[:, :2] = rng.normal(size=(nenv, 2, 4, 3))
    data.deformation_gradient += rng.uniform(-.1, .1, data.deformation_gradient.shape).astype(np.float32)
    data.dt = rng.uniform(0, .05, nenv).astype(np.float32)
    return data


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129, 2048])
def test_varied(nenv):
    from neuron_sim.mpm.core.mpm_deformation_update.kernel import build

    check(build(nnode=5, nparticle=5, nneighbor=4), varied(nenv), simulate)


@pytest.mark.simulator
def test_singular():
    from neuron_sim.mpm.core.mpm_deformation_update.kernel import build

    data, _ = frame(7)
    data.grid_velocity[:, 1, 0] += 2
    result = check(build(nnode=5, nparticle=5, nneighbor=4), data, simulate)
    np.testing.assert_array_equal(result[2][data.dt != 0, 0], 0.)
    np.testing.assert_array_equal(result[4][:, 0], 0)


def nonfinite(leaf, launch):
    data, _ = frame(7)
    data.grid_velocity[1, 0] = [np.inf, -np.inf, np.nan]
    data.grid_velocity[3, 0] = np.nan
    data.node_index[:, 1] = -9
    data.weight_gradient[:, 1] = np.inf
    with np.errstate(invalid='ignore'):
        gradient, updated, ratio, _, flipped = check(leaf, data, launch)
    assert np.isinf(gradient[1, 0, :2]).all() and np.isnan(gradient[1, 0, 2]).all()
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(updated).all(axis=(1, 2, 3))), [3])
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(ratio).any(axis=1)), [3])
    assert not flipped[3, 0]


@pytest.mark.simulator
def test_nonfinite():
    from neuron_sim.mpm.core.mpm_deformation_update.kernel import build

    nonfinite(build(nnode=5, nparticle=5, nneighbor=4), simulate)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.core.mpm_deformation_update.kernel import build
    from tests.support.compiled import namespace

    leaf = build(nnode=5, nparticle=5, nneighbor=4)
    folder = tmp_path_factory.mktemp('deformation')
    compiler = namespace()
    initial, _ = frame(128)
    ports = next(leaf.batches(initial))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](leaf.function, *ports, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    check(leaf, initial, lambda kernel, args: outputs)
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
    assert report['instructions']['DMA'] == 12
    assert compiler['instruction_counts'](folder)['GATHER'] == 3

    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(leaf.writes))]

    def replay(kernel, args):
        for name, array in zip(kernel.input_names, args, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return leaf, replay


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_two_launches(compiled, nenv):
    consecutive(*compiled, nenv)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [7, 129, 2048])
def test_varied_ports(compiled, nenv):
    leaf, replay = compiled
    check(leaf, varied(nenv), replay)


@pytest.mark.compiled
def test_compiled_nonfinite(compiled):
    nonfinite(*compiled)


@pytest.mark.compiled
@pytest.mark.parametrize('port', ['grid_velocity', 'node_index', 'weight_gradient', 'dt', 'particle_valid',
                                  'neighbor_valid', 'deformation_gradient'])
def test_tail_rebind(compiled, port):
    leaf, replay = compiled
    data, _ = frame(129)
    before = check(leaf, data, replay)
    if port == 'grid_velocity':
        data.grid_velocity[128, 3, 1] += 2
    elif port == 'node_index':
        data.node_index[128, 0, 1] = 2
    elif port == 'weight_gradient':
        data.weight_gradient[128, 0, 3, 0] = .25
    elif port == 'dt':
        data.dt[128] = 0.
    elif port == 'particle_valid':
        data.particle_valid[128, 0] = False
    elif port == 'neighbor_valid':
        data.neighbor_valid[128, 0, 3] = False
    else:
        data.deformation_gradient[128, 0, 2, 0] += 1
    after = check(leaf, data, replay)
    changed = np.any(before[1] != after[1], axis=(-1, -2))
    np.testing.assert_array_equal(np.argwhere(changed), [[128, 0]])
