"""Scalar float64 pair enumeration for SPH viscosity, then real NKI batches against the float32 array reference.

The reference cases are independent of the reference gather.
The compiled cases build a trn2 NEFF and run the instruction-level simulation for every physical batch.
"""

import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity
from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity as numpy_ref


def _reference(pos, vel, mass, density, smoothing_length, viscosity, valid, pair, pair_valid, *, round32=False):
    """Use Python doubles; model each float32 rounding only for the non-dyadic cloud."""
    def rounded(value):
        return float(np.float32(value)) if round32 else value

    radius = float(smoothing_length)
    scale = rounded(rounded(45 / math.pi) / radius**6)
    weight = np.zeros(pair_valid.shape)
    forces = np.zeros((*pair.shape, 3))
    net = np.zeros(pos.shape)
    for env, records in enumerate(pair):
        for slot, (first, second) in enumerate(records):
            if not pair_valid[env, slot]:
                continue
            left, right = (env, first), (env, second)
            if not all(valid[idx] and 0 < mass[idx] < math.inf and 0 < density[idx] < math.inf
                       and all(map(math.isfinite, (*pos[idx], *vel[idx]))) for idx in (left, right)):
                continue
            squared = 0.0
            for axis in range(3):
                offset = rounded(float(pos[left][axis]) - float(pos[right][axis]))
                squared = rounded(squared + rounded(offset * offset))
            distance = rounded(math.sqrt(squared))
            if distance >= radius:
                continue
            kernel = rounded(scale * rounded(radius - distance))
            weight[env, slot] = kernel
            volumes = [rounded(float(mass[idx]) / float(density[idx])) for idx in (left, right)]
            drag = rounded(rounded(viscosity * rounded(math.prod(volumes))) * kernel)
            for axis in range(3):
                speed = rounded(float(vel[right][axis]) - float(vel[left][axis]))
                force = rounded(drag * speed)
                forces[env, slot, :, axis] = force, -force
                net[left][axis] = rounded(net[left][axis] + force)
                net[right][axis] = rounded(net[right][axis] - force)
    return weight, forces, net


def _check(data, *, round32=False):
    dtype = data['pos'].dtype
    expected = _reference(**data, round32=round32 and dtype == np.float32)
    with np.errstate(all='raise'):
        actual = sph_viscosity(**data)
    for result, reference in zip(actual, expected, strict=True):
        assert_array_equal(result, reference.astype(dtype), strict=True)
    _, forces, net = actual
    assert_array_equal(forces[:, :, 0], -forces[:, :, 1])
    env, slot = np.nonzero(np.any(forces[:, :, 0] != 0, axis=-1))
    first, second = data['pair'][env, slot].T
    relative = data['vel'][env, first] - data['vel'][env, second]
    assert np.all(np.sum(relative * forces[env, slot, 0], axis=-1) < 0)
    assert np.all(np.sum(net * np.where(net != 0, data['vel'], 0), axis=(1, 2)) <= 0)
    return actual


def _star(dtype):
    return dict(pos=np.array([[[0, 0, 0], [1, 0, 0], [0, -1, 0]]], dtype),
                vel=np.array([[[0, 0, 0], [2, 0, 0], [0, -1, 0]]], dtype),
                mass=np.array([[2, 4, 1]], dtype), density=np.array([[1, 8, 4]], dtype),
                smoothing_length=2, viscosity=0.5, valid=np.ones((1, 3), bool),
                pair=np.array([[[0, 1], [2, 0]]], np.int32), pair_valid=np.ones((1, 2), bool))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('distance', [0, 1, 2, 3])
def test_two_particles(dtype, distance):
    data = _star(dtype)
    for name in ('pos', 'vel', 'mass', 'density', 'valid'):
        data[name] = data[name][:, :2]
    data['pos'][0, 1, 0] = distance
    data['pair'] = data['pair'][:, :1]
    data['pair_valid'] = data['pair_valid'][:, :1]
    weight, forces, net = _check(data)
    expected = dtype(45 * max(2 - distance, 0) / (64 * math.pi))
    assert weight.item() == expected
    assert_array_equal(forces[0, 0, 0], [expected, 0, 0])
    assert_array_equal(net[0], forces[0, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_shared_center(dtype):
    data = _star(dtype)
    _, forces, net = _check(data)
    scale = dtype(45 / (64 * math.pi))
    assert_array_equal(net[0, 0], [scale, -scale / 4, 0])
    assert_array_equal(net.sum(axis=1), 0)
    assert_array_equal(net[0, 0], forces[0, 0, 0] + forces[0, 1, 1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_repeated_pair(dtype):
    data = _star(dtype)
    data['pair'][0, 1] = [1, 0]
    _, forces, net = _check(data)
    assert_array_equal(net[0, 0], 2 * forces[0, 0, 0])
    assert_array_equal(net[0, 2], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('change', ['slots', 'endpoints', 'boost'])
def test_permutation_and_boost(dtype, change):
    data = _star(dtype)
    weight, forces, net = _check(data)
    if change == 'slots':
        data['pair'] = data['pair'][:, ::-1]
        weight, forces = weight[:, ::-1], forces[:, ::-1]
    elif change == 'endpoints':
        data['pair'] = data['pair'][:, :, ::-1]
        forces = forces[:, :, ::-1]
    else:
        data['vel'] += [8, -4, 2]
    changed = _check(data)
    assert_array_equal(changed[0], weight)
    assert_array_equal(changed[1], forces)
    assert_array_equal(changed[2], net)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('mode', ['uniform', 'inviscid'])
def test_reference_no_drag(dtype, mode):
    data = _star(dtype)
    if mode == 'uniform':
        data['vel'][:] = [1, 2, -4]
    else:
        data['viscosity'] = 0
    weight, forces, net = _check(data)
    assert np.all(weight > 0)
    assert_array_equal(forces, 0)
    assert_array_equal(net, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('field', 'bad'), [('density', 0), ('density', -1), ('density', np.nan),
                                           ('density', np.inf), ('mass', 0), ('vel', np.inf), ('pos', np.nan)])
def test_reference_isolation(dtype, field, bad):
    data = _star(dtype)
    data[field][0, 1] = bad
    weight, forces, net = _check(data)
    assert weight[0, 0] == 0 < weight[0, 1]
    assert_array_equal(forces[0, 0], 0)
    assert_array_equal(net[0, 1], 0)
    assert net[0, 0, 1] < 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_revoke_frame(dtype):
    data = _star(dtype)
    _, _, old = _check(data)
    data['pair_valid'][0, 1] = False
    _, _, remaining = _check(data)
    assert_array_equal(remaining[0, 0], -old[0, 1])
    data['pair'][0, 1] = [-1, 999]
    data['valid'][0, 1] = False
    for result in _check(data):
        assert_array_equal(result, 0)
    assert old[0, 0, 1] < 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('bad', [[0, 0], [-1, 0], [1, 3]])
def test_reference_bad_active_pair(dtype, bad):
    data = _star(dtype)
    data['pair'][0, 0] = bad
    with pytest.raises(ValueError, match='distinct particle IDs'):
        sph_viscosity(**data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('name', 'value'), [('smoothing_length', 0), ('smoothing_length', np.inf),
                                            ('viscosity', -1), ('viscosity', np.nan)])
def test_reference_bad_parameter(dtype, name, value):
    data = _star(dtype)
    data[name] = value
    with pytest.raises(ValueError, match=name):
        sph_viscosity(**data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_cloud(dtype, nenv):
    rng = np.random.default_rng(7007)
    shape = (nenv, 9)
    pairs = np.stack(np.triu_indices(shape[1], 1), axis=1)
    data = dict(pos=rng.uniform(-1, 1, (*shape, 3)).astype(dtype),
                vel=rng.normal(size=(*shape, 3)).astype(dtype),
                mass=rng.uniform(0.25, 3, shape).astype(dtype), density=rng.uniform(1, 5, shape).astype(dtype),
                smoothing_length=1.25, viscosity=0.125, valid=rng.random(shape) > 0.1,
                pair=np.stack([rng.permutation(pairs) for _ in range(nenv)]),
                pair_valid=rng.random((nenv, len(pairs))) > 0.1)
    weight, _, net = _check(data, round32=True)
    assert np.any(weight > 0) and np.any(weight == 0)
    assert np.any(net != 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_empty(dtype):
    data = _star(dtype)
    for name in ('pos', 'vel', 'mass', 'density', 'valid', 'pair', 'pair_valid'):
        data[name] = data[name][:, :0]
    _check(data)


def star(nenv):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), nenv, axis=0)

    data = dict(pos=batch([[0, 0, 0], [.5, .25, 0], [0, -.5, .5], [0, 0, 0], [2, 1, 0], [0, 0, 2]]),
                vel=batch([[0, 0, 0], [2, 1, -1], [-1, 3, 2], [1, -2, 3], [3, 1, 2], [1, 1, 1]]),
                mass=batch([1, 3, 2, 4, 1, 2]), density=batch([2, 5, 3, 2, 1, 1]),
                smoothing_length=2., viscosity=np.full(nenv, .25, np.float32), valid=np.ones((nenv, 6), bool),
                pair=batch([[0, 1], [2, 0], [0, 3], [0, 4], [5, 0], [1, 2], [1, 0], [-99, 12345]], np.int64),
                pair_valid=batch([1, 1, 1, 1, 1, 1, 1, 0], bool))
    data['vel'][:, 1, 0] += np.arange(nenv) / 32
    return data


def cloud(nenv):
    rng = np.random.default_rng(7007)
    shape = (nenv, 9)
    pairs = np.stack(np.triu_indices(shape[1], 1), axis=1)
    return dict(pos=rng.uniform(-1, 1, (*shape, 3)).astype(np.float32),
                vel=rng.normal(size=(*shape, 3)).astype(np.float32),
                mass=rng.uniform(.25, 3, shape).astype(np.float32), density=rng.uniform(1, 5, shape).astype(np.float32),
                smoothing_length=1.25, viscosity=.125, valid=rng.random(shape) > .1,
                pair=np.stack([rng.permutation(pairs) for _ in range(nenv)]),
                pair_valid=rng.random((nenv, len(pairs))) > .1)


def reference(data):
    mu = np.asarray(data['viscosity'])
    if mu.ndim == 0:
        return numpy_ref(**data)
    parts = []
    for env, value in enumerate(mu):
        frame = {key: array[env:env + 1] for key, array in data.items() if key not in ('smoothing_length', 'viscosity')}
        parts.append(numpy_ref(**frame, smoothing_length=data['smoothing_length'], viscosity=value))
    return tuple(np.concatenate(field) for field in zip(*parts, strict=True))


def check(data, outputs):
    expected = reference(data)
    weight, forces, net, active = outputs
    assert_array_equal(active, (expected[0] > 0).astype(np.int32), strict=True)
    assert_array_equal(forces[:, :, 0], -forces[:, :, 1])
    for name, actual, target in zip(('weight', 'forces', 'net'), outputs[:3], expected, strict=True):
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        for mask in (np.isnan, np.isposinf, np.isneginf):
            assert_array_equal(mask(actual), mask(target))
        assert_array_equal(actual[target == 0], 0)
        finite = np.isfinite(target)
        ratio = np.zeros(target.shape)
        values = target[finite].astype(np.float64)
        ratio[finite] = np.abs(actual[finite] - values) / (1 + np.abs(values))
        if ratio.size:
            index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
            assert ratio[index] <= 1.9073486e-06, (name, index, actual[index], target[index])
    assert_array_equal(forces[active == 0], 0)
    return weight, forces, net, active


def simulate(data, group=1):
    from neuron_sim.sph.core.sph_viscosity import kernel
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        outputs = kernel.run(**data, G=group)
    return check(data, outputs)


def tail_frames(launch, nenv):
    data = star(nenv)
    before = launch(data)
    assert_array_equal(before[3][-1], [1, 1, 1, 0, 0, 1, 1, 0])
    assert np.all(before[2][-1, 3] != 0)
    data['viscosity'][-1] *= 2
    changed = launch(data)
    assert_array_equal(changed[0], before[0])
    assert_array_equal(changed[3], before[3])
    for field in (1, 2):
        assert_array_equal(changed[field][:-1], before[field][:-1])
        assert_array_equal(changed[field][-1], 2 * before[field][-1])
    data['pair_valid'][-1, 2] = False
    after = launch(data)
    for old, new in zip(changed, after, strict=True):
        assert_array_equal(new[:-1], old[:-1])
    assert after[3][-1, 2] == 0 and after[3][-1, 0] == 1
    assert_array_equal(after[2][-1, 3], 0)
    assert np.any(after[2][-1, 0] != changed[2][-1, 0])


def replace_frame(launch):
    data = star(7)
    before = launch(data)
    data['pair'][:, :3] = [[2, 3], [1, 3], [3, 2]]
    data['pair_valid'][:, 3:] = False
    data['vel'] *= -2
    after = launch(data)
    assert np.all(before[2][:, 0] != 0)
    assert_array_equal(after[2][:, 0], 0)
    assert np.any(after[2][:, 3] != 0)
    data['pair_valid'][:] = False
    for field in launch(data):
        assert_array_equal(field, 0)


def isolation(launch):
    data = star(8)
    data['density'][:4, 1] = [0, -1, np.nan, np.inf]
    data['mass'][4, 1] = -np.inf
    data['vel'][5, 1, 2] = np.inf
    data['pos'][6, 1, 0] = np.nan
    data['valid'][7, 1] = False
    _, _, net, active = launch(data)
    assert_array_equal(net[:, 1], 0)
    assert_array_equal(active[:, [0, 5, 6]], 0)
    assert_array_equal(active[:, 1:3], 1)
    assert np.all(net[:, 3] != 0)


def no_drag(launch, mode):
    data = star(7)
    if mode == 'uniform':
        data['vel'][:] = [1, -2, 3]
    else:
        data['viscosity'][:] = 0
    weight, forces, net, active = launch(data)
    assert np.all(weight[:, 2] > weight[:, 0]) and np.all(active[:, :3])
    assert_array_equal(forces, 0)
    assert_array_equal(net, 0)


def support(launch):
    data = star(7)
    data['smoothing_length'] = 1.3
    data['pos'][:, 5, 2] = 1.3
    data['pos'][0, 5, 2] = 1.29
    _, _, net, active = launch(data)
    assert_array_equal(active[:, 4], [1, 0, 0, 0, 0, 0, 0])
    assert_array_equal(net[1:, 5], 0)


@pytest.mark.simulator
def test_kernel_support():
    support(simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_tail(nenv):
    tail_frames(simulate, nenv)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_cloud(nenv):
    simulate(cloud(nenv))


@pytest.mark.simulator
def test_kernel_grouped():
    simulate(cloud(129), group=2)


@pytest.mark.simulator
def test_kernel_frame():
    replace_frame(simulate)


@pytest.mark.simulator
def test_kernel_isolation():
    isolation(simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['uniform', 'inviscid'])
def test_kernel_no_drag(mode):
    no_drag(simulate, mode)


@pytest.mark.simulator
@pytest.mark.parametrize('bad', [[0, 0], [-1, 2], [2, 6]])
def test_kernel_bad_active_pair(bad):
    from neuron_sim.sph.core.sph_viscosity import kernel

    data = star(7)
    data['pair'][-1, 0] = bad
    with pytest.raises(ValueError, match='distinct particle IDs'):
        kernel.run(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('field,value', [('viscosity', -1), ('viscosity', np.nan),
                                         ('smoothing_length', 0), ('smoothing_length', np.inf)])
def test_kernel_bad_parameter(field, value):
    from neuron_sim.sph.core.sph_viscosity import kernel

    data = star(1)
    data[field] = value
    with pytest.raises(ValueError, match=field):
        kernel.run(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('particles', [0, 6])
def test_kernel_empty(particles):
    data = star(7)
    for name in ('pos', 'vel', 'mass', 'density', 'valid'):
        data[name] = data[name][:, :particles]
    for name in ('pair', 'pair_valid'):
        data[name] = data[name][:, :0]
    simulate(data)


@pytest.fixture
def launch(tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_viscosity import kernel
    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compile_trn2 = compiled.namespace()['compile_trn2']
    programs = {}
    serial = count()

    def run(data, group=1):
        bound = kernel.bind(**data)
        particles, slots = bound.pos.shape[1], bound.pair.shape[1]
        key = particles, slots, group
        if key not in programs:
            programs[key] = kernel.build(*key)
        leaf = programs[key]
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        batches = []
        width = 128 * group
        for batch, args in enumerate(leaf.batches(bound)):
            folder = tmp_path / f'compile-{next(serial)}'
            folder.mkdir()
            neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff) == folder / 'kernel.neff' and Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            weight, forces, net, active = outputs
            assert weight.shape == active.shape == (128, group, slots, 1)
            assert forces.shape == (128, group, slots, 6) and net.shape == (128, group, particles, 3)
            rows = min(width, bound.nenv - batch * width)
            batches.append((weight.reshape(width, slots)[:rows], forces.reshape(width, slots, 2, 3)[:rows],
                            net.reshape(width, particles, 3)[:rows], active.reshape(width, slots)[:rows]))
        return check(data, tuple(np.concatenate(field) for field in zip(*batches, strict=True)))

    return run


@pytest.mark.compiled
def test_compiled_support(launch):
    support(launch)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_tail(launch, nenv):
    tail_frames(launch, nenv)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_cloud(launch, nenv):
    launch(cloud(nenv))


@pytest.mark.compiled
def test_compiled_grouped(launch):
    launch(cloud(129), group=2)


@pytest.mark.compiled
def test_compiled_frame(launch):
    replace_frame(launch)


@pytest.mark.compiled
def test_compiled_isolation(launch):
    isolation(launch)


@pytest.mark.compiled
@pytest.mark.parametrize('mode', ['uniform', 'inviscid'])
def test_compiled_no_drag(launch, mode):
    no_drag(launch, mode)


@pytest.mark.compiled
def test_full_slots(launch):
    data = star(7)
    data['pair'][:, -1] = [3, 1]
    data['pair_valid'][:] = True
    _, forces, _, active = launch(data)
    assert np.all(active[:, -1]) and np.all(forces[:, -1] != 0)
