"""Independent scalar sums for moving SPH boundaries, then the kernel against the reference.

The kernel cases run each boundary scenario in NKI and in the trn2 compiler simulator.
"""

import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary as numpy_ref


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(
        pos=batch([[1, 2, 3], [1.5, 2.5, 3], [5, 6, 7]]),
        vel=batch([[1, 0, -2], [0, 3, 1], [0, 0, 0]]),
        mass=batch([1, 2, 3]), fluid_density=batch([2, 5, 3]), valid=batch([1, 1, 1], bool),
        boundary_pos=batch([[1.5, 2, 3], [1, 2.25, 3.5], [1, 2, 2.5]]),
        boundary_mass=batch([2, 0.5, 1]), boundary_valid=batch([1, 1, 1], bool),
        wall_id=batch([1, 0, 1], int), wall_center=batch([[0, 1, 2], [1, 1, 3], [4, 5, 6]]),
        wall_vel=batch([[1, -2, 3], [-1, 2, 0], [0, 0, 0]]),
        wall_omega=batch([[2, 1, -1], [0, 0, 3], [0, 0, 0]]),
        pair=batch([[0, 0], [1, 1], [0, 2], [1, 0], [0, 1]], int),
        pair_valid=batch([1, 1, 1, 1, 1], bool), smoothing_length=1,
        reference_density=4, pressure_coefficient=3, viscosity=0.25,
    )


def cross(left, right):
    return [left[one] * right[two] - left[two] * right[one] for one, two in [(1, 2), (2, 0), (0, 1)]]


def reference(data):
    pos = data['pos']
    real = pos.dtype.type
    radius = real(data['smoothing_length'])
    poly = real(315 / (64 * math.pi)) / (radius * radius * radius)
    extra, density, pressure = (np.zeros_like(data['mass']) for _ in range(3))
    normal, drag = np.zeros_like(pos), np.zeros_like(pos)
    force, torque = np.zeros_like(data['wall_center']), np.zeros_like(data['wall_center'])
    for env, pairs in enumerate(data['pair']):
        interactions = []
        for slot, (particle, sample) in enumerate(pairs):
            if not data['pair_valid'][env, slot]:
                continue
            fluid, boundary = (env, particle), (env, sample)
            if not data['valid'][fluid] or not data['boundary_valid'][boundary]:
                continue
            offset = pos[fluid] - data['boundary_pos'][boundary]
            squared = sum(component * component for component in offset)
            if squared >= radius * radius:
                continue
            shape = 1 - squared / (radius * radius)
            extra[fluid] += data['boundary_mass'][boundary] * (poly * (shape * shape * shape))
            interactions.append((fluid, boundary, offset, squared, shape))
        for particle in np.flatnonzero(data['valid'][env]):
            index = env, particle
            density[index] = data['fluid_density'][index] + extra[index]
            pressure[index] = (density[index] - data['reference_density']) * data['pressure_coefficient']
        for fluid, boundary, offset, squared, shape in interactions:
            wall = env, data['wall_id'][boundary]
            lever = data['boundary_pos'][boundary] - data['wall_center'][wall]
            spin = cross(data['wall_omega'][wall], lever)
            rho = density[fluid]
            term = pressure[fluid] / (rho * rho)
            mass = data['mass'][fluid]
            sample_mass = data['boundary_mass'][boundary]
            volumes = (mass / rho) * (sample_mass / rho)
            laplace = real(45 / math.pi) / radius**6 * (radius - real(math.sqrt(squared)))
            opposite = []
            for axis in range(3):
                gradient = -6 * poly / (radius * radius) * shape * shape * offset[axis]
                push = -mass * sample_mass * (term + term) * gradient
                slip = data['wall_vel'][wall][axis] + spin[axis] - data['vel'][fluid][axis]
                shear = data['viscosity'] * volumes * laplace * slip
                normal[fluid][axis] += push
                drag[fluid][axis] += shear
                opposite.append(-push - shear)
            force[wall] += opposite
            torque[wall] += cross(lever, opposite)
    return extra, density, pressure, normal, drag, force, torque


def check(data):
    expected = reference(data)
    actual = sph_boundary(**data)
    for result, target in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, target, strict=True)
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('motion', ['translation', 'rotation', 'static', 'matched'])
def test_motion(dtype, motion):
    data = scene(dtype)
    data['pair_valid'][:, 1:] = False
    if motion in ('rotation', 'static'):
        data['wall_vel'].fill(0)
    if motion in ('translation', 'static'):
        data['wall_omega'].fill(0)
    if motion == 'matched':
        data['vel'][0, 0] = [-4, 3.5, 0]
    _, _, _, normal, drag, force, torque = check(data)
    assert bool(drag.any()) == (motion != 'matched')
    assert normal.any() and torque.any()
    np.testing.assert_array_equal(force[0, 1], -(normal + drag)[0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['both', 'pressure', 'viscosity', 'duplicate', 'wider'])
def test_shared_walls(dtype, mode):
    data = scene(dtype)
    if mode == 'pressure':
        data['viscosity'] = 0
    if mode == 'viscosity':
        data['pressure_coefficient'] = 0
    if mode == 'duplicate':
        data['pair'][0, -1] = [0, 0]
    if mode == 'wider':
        data['smoothing_length'] = 2
    extra, density, _, normal, drag, force, torque = check(data)
    assert np.all(extra[0, :2] > 0) and density[0, 2] == 3
    assert bool(normal.any()) == (mode != 'viscosity')
    assert bool(drag.any()) == (mode != 'pressure')
    assert not force[0, 2].any() and not torque[0, 2].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('distance', [0, 1, 1.5])
def test_support(dtype, distance):
    data = scene(dtype)
    data['pair_valid'][:, 1:] = False
    data['boundary_pos'][0, 0] = [1 + distance, 2, 3]
    extra, _, _, normal, drag, *_ = check(data)
    assert not normal.any()
    assert bool(extra.any()) == bool(drag.any()) == (distance == 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('empty', ['slots', 'padding', 'particles'])
def test_clear_frame(dtype, empty):
    data = scene(dtype)
    assert check(data)[5].any()
    if empty == 'slots':
        for name in ('pair', 'pair_valid'):
            data[name] = data[name][:, :0]
    elif empty == 'padding':
        data['pair_valid'].fill(False)
        data['pair'].fill(-999)
    else:
        data['boundary_valid'].fill(False)
        data['boundary_pos'].fill(np.nan)
        data['wall_id'].fill(-1)
    extra, density, _, *forces = check(data)
    np.testing.assert_array_equal(density, data['fluid_density'])
    assert not extra.any() and not any(field.any() for field in forces)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [7, 129])
def test_isolated_environments(dtype, count):
    data = scene(dtype, count)
    data['wall_vel'][:, 1, 0] += np.arange(count)
    data['wall_id'][1::2, 0] = 0
    data['valid'][::3, 1] = False
    data['fluid_density'][::3, 1] = np.nan
    data['boundary_valid'][1::4, 1] = False
    data['pair_valid'][::5, 2:] = False
    check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['pair', 'wall_id'])
def test_invalid_index(dtype, field):
    data = scene(dtype)
    data[field][0, 0] = -1
    with pytest.raises(ValueError, match='out of range'):
        sph_boundary(**data)


LIMIT = 16 * np.finfo(np.float32).eps


def _active(frame):
    mask = np.zeros_like(frame['pair_valid'], dtype=np.int32)
    env, slot = np.nonzero(frame['pair_valid'])
    particle, sample = frame['pair'][env, slot].T
    delta = frame['pos'][env, particle] - frame['boundary_pos'][env, sample]
    radius = np.float32(frame['smoothing_length'])
    mask[env, slot] = (frame['valid'][env, particle] & frame['boundary_valid'][env, sample]
                       & (np.sum(delta * delta, axis=-1) < radius * radius))
    return mask


def _check(actual, expected):
    from neuron_sim.sph.boundary.sph_boundary import kernel

    worst = (-1., '', ())
    for name, result, ref in zip(kernel.BINDING.writes[:-1], actual, expected, strict=True):
        assert result.shape == ref.shape and result.dtype == ref.dtype == np.float32
        for classify in (np.isnan, np.isposinf, np.isneginf):
            assert_array_equal(classify(result), classify(ref))
        assert_array_equal(result[ref == 0], 0.)
        if not ref.size:
            continue
        finite = np.isfinite(ref)
        ratio = np.zeros(ref.shape, np.float64)
        target = ref[finite].astype(np.float64)
        ratio[finite] = np.abs(result[finite].astype(np.float64) - target) / (np.abs(target) + 1)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio[index]), name, index))
    assert worst[0] <= float(LIMIT), worst


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_boundary import kernel
    from tests.support import compiled
    from tests.support import kernel_contract_checks as _testing

    serial = count()
    if request.param == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compile_trn2 = compiled.namespace()['compile_trn2']

    def execute(leaf, inputs):
        if request.param == 'level1':
            with _testing.simulator_only():
                return leaf.simulate_batch(*inputs)
        folder = tmp_path / f'batch-{next(serial)}'
        folder.mkdir()
        path, outputs = compile_trn2(leaf.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path) == folder / 'kernel.neff' and Path(path).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        return outputs

    def compare(frame, group=1, leaf=None):
        expected = numpy_ref(**frame)
        mask = _active(frame)
        data = kernel.bind(**frame)
        if leaf is None:
            leaf = kernel.build(*(max(1, size) for size in data.sizes), G=group)
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        batches = []
        for inputs in leaf.batches(data):
            outputs = execute(leaf, inputs)
            batch = []
            for tile, ref in zip(outputs, (*expected, mask), strict=True):
                assert tile.dtype == ref.dtype
                assert tile.shape == (128, group, max(1, ref.shape[1]), 3 if ref.ndim == 3 else 1)
                batch.append(tile.reshape(128 * group, -1, *ref.shape[2:])[:, :ref.shape[1]])
            batches.append(batch)
        actual = [np.concatenate(chunks)[:data.nenv] for chunks in zip(*batches, strict=True)]
        assert_array_equal(actual.pop(), mask, strict=True)
        _check(actual, expected)
        return actual

    return compare


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('mode', ['static', 'translation', 'rotation', 'both'])
def test_shared_wall(launch, mode, nenv):
    frame = scene(np.float32, nenv)
    frame['wall_id'][1::2] = [0, 1, 0]
    frame['fluid_density'][:, 1] += np.arange(nenv) / 256
    frame['wall_vel'][:, 1, 2] += np.arange(nenv) / 64
    if mode in ('static', 'rotation'):
        frame['wall_vel'].fill(0)
    if mode in ('static', 'translation'):
        frame['wall_omega'].fill(0)
    increment, _, pressure, normal, drag, reaction, torque = launch(frame)
    assert np.all(increment[:, :2] > 0) and np.all(pressure[:, 2] < 0)
    assert np.any(normal) and np.any(drag) and np.any(torque)
    for field in (normal, drag, reaction, torque):
        assert_array_equal(field[:, 2], 0.)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['duplicate', 'coincident', 'support', 'outside', 'matched', 'inviscid',
                                  'invalid', 'padding', 'empty', 'no_slots', 'no_objects', 'materials', 'nonfinite'])
def test_paths(launch, mode):
    from neuron_sim.sph.boundary.sph_boundary import kernel

    frame = scene(np.float32, 7)
    if mode == 'duplicate':
        frame['pair'][:, -1] = frame['pair'][:, 0]
    elif mode in ('coincident', 'support', 'outside'):
        frame['pair_valid'][:, 1:] = False
        frame['boundary_pos'][:, 0] = frame['pos'][:, 0]
        frame['boundary_pos'][:, 0, 0] += {'coincident': 0., 'support': 1., 'outside': 1.5}[mode]
    elif mode == 'matched':
        frame['wall_omega'].fill(0)
        frame['wall_vel'][:] = frame['vel'][:] = [1., 2., -3.]
    elif mode == 'inviscid':
        frame['viscosity'] = 0.
    elif mode == 'invalid':
        frame['valid'][:, 0] = False
        frame['boundary_valid'][:, 1] = False
        frame['wall_id'][:, 1] = -42
        frame['fluid_density'][:, 0] = np.nan
        frame['boundary_mass'][:, 1] = np.inf
    elif mode in ('padding', 'empty'):
        start = 0 if mode == 'empty' else 3
        frame['pair_valid'][:, start:] = False
        frame['pair'][:, start:] = [-100, 9999]
    elif mode in ('no_slots', 'no_objects'):
        for name in kernel.BINDING.reads[:14] if mode == 'no_objects' else ('pair', 'pair_valid'):
            frame[name] = frame[name][:, :0]
    elif mode == 'materials':
        frame['pressure_coefficient'] = np.arange(1, 8, dtype=np.float32)[:, None]
        frame['reference_density'] = np.array([6., 4., 2.], np.float32)
        frame['smoothing_length'] = 1.3
    elif mode == 'nonfinite':
        frame['fluid_density'][:3, 2] = [np.nan, np.inf, -np.inf]
        frame['wall_vel'][4, 0, 1] = np.nan
    increment, _, _, normal, drag, reaction, torque = launch(frame)
    if mode in ('matched', 'inviscid'):
        assert_array_equal(drag, 0.)
    if mode == 'coincident':
        assert_array_equal(normal, 0.)
        assert np.any(drag)
    if mode in ('support', 'outside', 'empty', 'no_slots'):
        for field in (increment, normal, drag, reaction, torque):
            assert_array_equal(field, 0.)


@pytest.mark.simulator
def test_runtime_switch(launch):
    from neuron_sim.sph.boundary.sph_boundary import kernel

    frame = scene(np.float32, 129)
    leaf = kernel.build(3, 3, 3, 5)
    before = launch(frame, leaf=leaf)
    frame['wall_omega'][-1] = frame['wall_vel'][-1] = 0.
    after = launch(frame, leaf=leaf)
    for first, second in zip(before, after, strict=True):
        assert_array_equal(first[:-1], second[:-1])
    assert np.any(before[6][-1] != after[6][-1])
    frame['wall_id'][:, :] = 2
    frame['pair'][:, 0] = [1, 1]
    last = launch(frame, leaf=leaf)
    assert_array_equal(last[5][:, :2], 0.)
    assert np.any(last[5][:, 2])


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), [(7, 1), (257, 2)])
def test_cloud(launch, nenv, group):
    rng = np.random.default_rng(110)
    frame = scene(np.float32, nenv)
    for name in ('pos', 'boundary_pos', 'wall_center', 'wall_vel', 'wall_omega', 'vel'):
        frame[name][:] = rng.uniform(-.6, .6, frame[name].shape)
    frame['pair'] = rng.integers(3, size=(nenv, 9, 2))
    frame['wall_id'][:] = rng.integers(3, size=(nenv, 3))
    frame['pair_valid'] = rng.random((nenv, 9)) > .15
    frame['valid'][:] = rng.random((nenv, 3)) > .1
    frame['boundary_valid'][:] = rng.random((nenv, 3)) > .1
    frame['smoothing_length'] = 1.15
    launch(frame, group)


@pytest.mark.simulator
def test_distinct_capacities(launch):
    frame = scene(np.float32, 2049)
    for name in ('pos', 'vel', 'mass', 'fluid_density', 'valid'):
        frame[name] = frame[name][:, :2]
    for name in ('wall_center', 'wall_vel', 'wall_omega'):
        frame[name] = frame[name][:, :1]
    frame['wall_id'].fill(0)
    rng = np.random.default_rng(910)
    frame['wall_omega'][:] = rng.uniform(-2, 2, frame['wall_omega'].shape)
    frame['pair_valid'][:] = rng.random(frame['pair_valid'].shape) > .25
    frame['pair_valid'][-1] = False
    result = launch(frame, 16)
    assert_array_equal(result[-1][-1], 0.)


@pytest.mark.simulator
def test_level1_public_entry():
    from neuron_sim.sph.boundary.sph_boundary import kernel
    from tests.support import kernel_contract_checks as _testing

    frame = scene(np.float32, 129)
    with _testing.simulator_only():
        actual = kernel.run(**frame)
    _check(actual, numpy_ref(**frame))
    frame['fluid_density'][-1, 0] = -10.
    with pytest.raises(ValueError, match='positive finite total density'):
        kernel.run(**frame)
