"""Analytic hydrostatic paths and independent nodal force sums.

The kernel cases drive independent device and float32 reference histories through physical batches.
The compiled cases compile for trn2 once per layout and replay the scheduled BIR with fresh inputs.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_volume_plastic.reference import mpm_volume_plastic
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, environments=1, particles=1):
    shape = (environments, particles)
    gradients = np.array([[-1, -2, 1], [1, 0, 0], [0, 2, 0], [0, 0, -1]], dtype)
    return dict(volume_ratio=np.ones(shape, dtype), plastic_ratio=np.ones(shape, dtype),
                reference_volume=np.full(shape, 2, dtype), bulk_modulus=8,
                compression_limit=0.75, expansion_limit=1.25,
                node_index=np.broadcast_to(np.arange(4), (*shape, 4)).copy(),
                weight_gradient=np.broadcast_to(gradients, (*shape, 4, 3)).copy(),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 4), bool), nnode=4)


def reference_check(data, trial, elastic, plastic, pressure, valid=True):
    shape = data['volume_ratio'].shape
    dtype = data['volume_ratio'].dtype
    result = mpm_volume_plastic(**data)
    expected = [np.broadcast_to(np.asarray(value, dtype), shape)
                for value in (trial, elastic, plastic, pressure)]
    valid = np.broadcast_to(valid, shape)
    slots = np.zeros(data['weight_gradient'].shape)
    grid = np.zeros((shape[0], data['nnode'], 3))
    for env, particle in np.ndindex(shape):
        key = env, particle
        if not valid[key]:
            continue
        volume = float(data['reference_volume'][key]) * float(data['volume_ratio'][key])
        for slot, enabled in enumerate(data['neighbor_valid'][key]):
            gradient = data['weight_gradient'][key][slot].tolist()
            if not enabled or not any(gradient):
                continue
            node = data['node_index'][key][slot]
            for axis, component in enumerate(gradient):
                force = volume * float(expected[3][key]) * component
                slots[env, particle, slot, axis] = force
                grid[env, node, axis] += force
    expected.extend((slots.astype(dtype), grid.astype(dtype), valid))
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)
    np.testing.assert_array_equal(result.elastic[valid] * result.plastic[valid], data['volume_ratio'][valid])
    return result


@pytest.mark.parametrize('path', [
    [(0.875, 0.875, 0.875, 1, 1), (0.75, 0.75, 0.75, 1, 2),
     (0.375, 0.375, 0.75, 0.5, 2), (0.5, 1, 1, 0.5, 0)],
    [(1.125, 1.125, 1.125, 1, -1), (1.25, 1.25, 1.25, 1, -2),
     (2.5, 2.5, 1.25, 2, -2), (2, 1, 1, 2, 0)],
    [(0.375, 0.375, 0.75, 0.5, 2), (0.5625, 1.125, 1.125, 0.5, -1),
     (2.5, 5, 1.25, 2, -2), (1.75, 0.875, 0.875, 2, 1),
     (0.75, 0.375, 0.75, 1, 2), (1, 1, 1, 1, 0)] * 2,
], ids=['compression', 'expansion', 'cycle'])
def test_history_path(dtype, path):
    data = reference_scene(dtype)
    for total, trial, elastic, plastic, pressure in path:
        data['volume_ratio'].fill(total)
        previous = data['plastic_ratio'].copy()
        result = reference_check(data, trial, elastic, plastic, pressure)
        np.testing.assert_array_equal(data['plastic_ratio'], previous)
        data['plastic_ratio'] = result.plastic


def test_pure_elastic(dtype):
    data = reference_scene(dtype, particles=5)
    data.update(compression_limit=0.125, expansion_limit=4)
    data['volume_ratio'][0] = [0.25, 0.5, 1, 1.5, 2]
    reference_check(data, data['volume_ratio'], data['volume_ratio'], 1, [6, 4, 0, -4, -8])


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_shared_and_repeated_nodes(dtype, environments):
    data = reference_scene(dtype, environments, 4)
    data.update(compression_limit=[0.75, 0.5, 0.875, 1], expansion_limit=[1.5, 1.25, 1.125, 1],
                bulk_modulus=[8, 16, 4, 0])
    data['volume_ratio'][:] = [0.375, 2.5, 1.875, 0.5]
    data['plastic_ratio'][:] = [1, 0.5, 2, 1]
    data['reference_volume'][:] = np.arange(1, environments + 1)[:, None] * np.array([1, 2, 3, 4])
    data['node_index'][:] = [[1, 1, 0, 2], [0, 2, 2, 1], [2, 1, 0, 0], [0, 1, 2, 3]]
    result = reference_check(data, [0.375, 5, 0.9375, 0.5], [0.75, 1.25, 0.9375, 1],
                             [0.5, 2, 2, 0.5], [2, -4, 0.25, 0])
    np.testing.assert_array_equal(result.grid_force.sum(axis=1), 0)


@pytest.mark.parametrize('field', ['volume_ratio', 'plastic_ratio', 'reference_volume'])
def test_invalid_volume_isolation(dtype, field):
    data = reference_scene(dtype, particles=6)
    data['volume_ratio'].fill(0.375)
    data[field][0, 1:] = [0, -1, np.nan, np.inf, -np.inf]
    data['node_index'][0, 1:] = -1
    data['weight_gradient'][0, 1:] = np.nan
    history = data['plastic_ratio'].copy()
    history[0, 0] = 0.5
    with np.errstate(all='raise'):
        reference_check(data, [0.375, 0, 0, 0, 0, 0], [0.75, 0, 0, 0, 0, 0], history,
                        [2, 0, 0, 0, 0, 0], [True, False, False, False, False, False])


def test_masked_slots_and_particles(dtype):
    data = reference_scene(dtype, particles=3)
    data['volume_ratio'].fill(2.5)
    data['particle_valid'][0, 0] = False
    data['neighbor_valid'][0, 1] = False
    data['node_index'][0, :2] = -1
    data['node_index'][0, 2, :2] = 4
    data['neighbor_valid'][0, 2, 0] = False
    data['weight_gradient'][0, 2, 0] = np.nan
    data['weight_gradient'][0, 2, 1] = 0
    reference_check(data, [0, 2.5, 2.5], [0, 1.25, 1.25], [1, 2, 2], [0, -2, -2], [False, True, True])


def test_bad_material_and_overflow(dtype):
    data = reference_scene(dtype, particles=5)
    data.update(bulk_modulus=[8, -1, 8, 8, 8], compression_limit=[0.75, 0.75, 0, 0.75, 0.75],
                expansion_limit=[1.25, 1.25, 1.25, np.nan, 1.25])
    data['volume_ratio'][0] = [2.5, 2.5, 2.5, 2.5, np.finfo(dtype).max]
    data['node_index'][0, 1:] = -1
    reference_check(data, [2.5, 0, 0, 0, 0], [1.25, 0, 0, 0, 0], [2, 1, 1, 1, 1],
                    [-2, 0, 0, 0, 0], [True, False, False, False, False])


def test_float32_roundoff():
    data = reference_scene(np.float32, particles=3)
    data['volume_ratio'][0] = [0.31, 0.97, 1.63]
    data['plastic_ratio'][0] = [0.83, 1.07, 1.17]
    data['reference_volume'][0] = [0.17, 0.29, 0.41]
    result = mpm_volume_plastic(**data)
    total = data['volume_ratio'].astype(np.float64)
    previous = data['plastic_ratio'].astype(np.float64)
    elastic = np.array([[0.75, total[0, 1] / previous[0, 1], 1.25]])
    pressure = 8 * (1 - elastic)
    slots = (pressure * total * data['reference_volume'])[..., None, None] * data['weight_gradient']
    errors = []
    for actual, target in [(result.trial, total / previous), (result.elastic, elastic),
                           (result.plastic, total / elastic), (result.pressure, pressure),
                           (result.elastic * result.plastic, total), (result.slot_force, slots)]:
        errors.append(np.max(abs(actual - target) / (abs(target) + 1)))
    errors.append(np.max(abs(result.grid_force - slots.sum(axis=1)) / (abs(slots).sum(axis=1) + 1)))
    ratios = np.asarray(errors) / (16 * np.finfo(np.float32).eps)
    assert np.all(ratios <= 1)
    np.testing.assert_array_equal(result.valid, True)
    assert result.plastic[0, 1] == previous[0, 1]


@pytest.mark.parametrize('node', [-1, 4])
def test_active_index(dtype, node):
    data = reference_scene(dtype)
    data['node_index'][0, 0, 0] = node
    with pytest.raises(IndexError, match='outside grid'):
        mpm_volume_plastic(**data)


CASES = ('elastic', 'compression', 'expansion', 'endpoints', 'unloaded', 'shared', 'isolated', 'masked', 'bad_limits',
         'bad_bulk', 'volume_ratio', 'plastic_ratio', 'reference_volume', 'overflow', 'random')


def scene(nenv, case='shared'):
    rng = np.random.default_rng(116 + nenv)
    shape = (nenv, 4)
    index = rng.integers(0, 5, (*shape, 3), dtype=np.int32)
    index[:, :, 0] = 1
    index[:, 0, 1] = 1
    gradient = rng.uniform(-1, 1, (*index.shape, 3)).astype(np.float32)
    data = SimpleNamespace(nenv=nenv, volume_ratio=np.full(shape, [.375, 2.5, .875, 1.125], np.float32),
                           plastic_ratio=np.ones(shape, np.float32), reference_volume=np.full(shape, 2, np.float32),
                           bulk_modulus=np.full(shape, [8, 4, 2, 0], np.float32),
                           compression_limit=np.full(shape, .75, np.float32),
                           expansion_limit=np.full(shape, 1.25, np.float32), node_index=index,
                           weight_gradient=gradient, particle_valid=np.ones(shape, bool),
                           neighbor_valid=np.ones(index.shape, bool))
    if case == 'elastic':
        data.compression_limit.fill(.125)
        data.expansion_limit.fill(4)
    elif case in ('compression', 'expansion'):
        data.volume_ratio.fill(.375 if case == 'compression' else 2.5)
    elif case == 'endpoints':
        data.volume_ratio[:] = [.75, 1.25, 1, 2]
        data.compression_limit[:, 3] = data.expansion_limit[:, 3] = 1
    elif case == 'unloaded':
        data.plastic_ratio[:] = [.77, .89, 1.27, .42]
        data.volume_ratio[:] = data.plastic_ratio
    elif case == 'isolated':
        data.neighbor_valid.fill(False)
        index.fill(-1)
        gradient.fill(np.nan)
    elif case == 'masked':
        data.particle_valid[::2, 0] = False
        data.neighbor_valid[:, :, 1] = False
        gradient[::2, 0] = np.nan
        gradient[:, :, 1] = np.nan
        gradient[:, :, 2] = 0
        index[:, :, 1:] = [-1, 999]
    elif case == 'bad_limits':
        data.compression_limit[::2] = [0, 1.1, np.nan, .75]
        data.expansion_limit[1::2] = [.9, np.inf, np.nan, 1.25]
    elif case == 'bad_bulk':
        data.bulk_modulus[:, 1:] = [-1, np.nan, np.inf]
    elif case in ('volume_ratio', 'plastic_ratio', 'reference_volume'):
        getattr(data, case)[::2, 1:] = [0, -1, np.nan]
        getattr(data, case)[1::2, 1:] = [np.inf, -np.inf, 0]
    elif case == 'overflow':
        data.volume_ratio[:, 1:] = np.finfo(np.float32).max
        data.plastic_ratio[:, 1] = .5
        data.reference_volume[:, 2] = .75
        data.bulk_modulus[:, 2] = 16
    elif case == 'random':
        for name, low, high in [('volume_ratio', .3, 2), ('plastic_ratio', .5, 1.5), ('reference_volume', .1, 1),
                                ('bulk_modulus', 1, 8), ('compression_limit', .5, .9), ('expansion_limit', 1.1, 1.6)]:
            getattr(data, name)[:] = rng.uniform(low, high, shape)
    return data


def check(kernel, launch, data, previous=None, step=1):
    fields = {name: getattr(data, name) for name in kernel.reads}
    if previous is not None:
        fields['plastic_ratio'] = previous
    expected = mpm_volume_plastic(**fields, nnode=5)
    batches = [launch(kernel, args) for args in kernel.batches(data)]
    bounds = np.zeros(expected.grid_force.shape)
    env, particle, slot = np.nonzero(data.neighbor_valid & expected.valid[..., None]
                                     & np.any(data.weight_gradient != 0, axis=-1))
    np.add.at(bounds, (env, data.node_index[env, particle, slot]), abs(expected.slot_force[env, particle, slot]))
    results = {}
    for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        raw = np.concatenate(parts)
        assert raw.shape[:2] == (128 * len(batches), kernel.G)
        assert raw.dtype == (np.int32 if name == 'valid' else np.float32)
        physical = raw.reshape(-1, *target.shape[1:])
        output, padding = physical[:data.nenv], physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(output[0], padding.shape))
        results[name] = output
        if name == 'valid':
            np.testing.assert_array_equal(output, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(output[~finite], target[~finite])
        scale = step * (bounds + 1) if name == 'grid_force' else abs(target.astype(float)) + 1
        ratio = np.zeros(target.shape)
        error = abs(output[finite].astype(float) - target[finite])
        ratio[finite] = error / (16 * np.finfo(np.float32).eps * scale[finite])
        worst = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio[worst] <= 1, (name, worst, ratio[worst])
        np.testing.assert_array_equal(output[target == 0], 0)
    unchanged = ~expected.valid | (expected.trial == expected.elastic)
    np.testing.assert_array_equal(results['plastic'][unchanged], data.plastic_ratio[unchanged])
    return results, expected.plastic


def frames(kernel, launch, nenv):
    data = scene(nenv)
    previous = None
    for step, (total, history) in enumerate([([.375, 2.5], [.5, 2]), ([.5625, 1.75], [.5, 2]),
                                              ([2.5, .375], [2, .5])], 1):
        data.volume_ratio[:, :2] = total
        data.bulk_modulus[:, :2] = [8 / step, 2 * step]
        data.compression_limit[:, 2] = .5 if step == 2 else .9375
        data.node_index[:] = (data.node_index + step) % 5
        data.neighbor_valid[:, 1, 1] = step != 2
        data.weight_gradient *= -1
        data.particle_valid[:, 3] = False
        actual, previous = check(kernel, launch, data, previous, step)
        np.testing.assert_array_equal(actual['plastic'][:, :2], np.broadcast_to(history, (nenv, 2)))
        data.plastic_ratio = actual['plastic']


def simulate(kernel, args):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate_batch(*args)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_material(case):
    from neuron_sim.mpm.material.mpm_volume_plastic.kernel import build
    from neuron_sim.runtime import conv as _conv

    kernel = build(nnode=5, nparticle=4, nneighbor=3)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    check(kernel, simulate, scene(2048 if case == 'random' else 7, case))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 2), (129, 1)])
def test_frames(nenv, group):
    from neuron_sim.mpm.material.mpm_volume_plastic.kernel import build

    frames(build(G=group, nnode=5, nparticle=4, nneighbor=3), simulate, nenv)


@pytest.fixture(scope='module', params=[1, 2])
def compiled(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.mpm.material.mpm_volume_plastic.kernel import build
    from neuron_sim.runtime.conv import CAPACITY

    kernel = build(G=request.param, nnode=5, nparticle=4, nneighbor=3)
    folder = tmp_path_factory.mktemp('plastic')
    from tests.support.compiled import namespace
    compile_trn2 = namespace()['compile_trn2']
    initial = scene(7)
    args = next(kernel.batches(initial))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
    assert report['instructions']['DMA'] == kernel.instructions['DMA'] == 17
    check(kernel, lambda leaf, packed: outputs, initial)

    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(leaf, packed):
        for name, array in zip(leaf.reads, packed, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return kernel, replay


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled_material(compiled, case):
    check(*compiled, scene(2048 if case == 'random' else 7, case))


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_frames(compiled, nenv):
    frames(*compiled, nenv)
