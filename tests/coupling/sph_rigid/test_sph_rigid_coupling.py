"""Independent pair sums, free motion and momentum budgets for boundary exchange.

The kernel cases exercise the same runtime bindings and frame transitions on the simulator and in the
compiled trn2 program.
"""

from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.sph_rigid.sph_rigid_coupling.reference import sph_rigid_coupling
from neuron_sim.coupling.sph_rigid.sph_rigid_coupling.reference import sph_rigid_coupling as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

dtypes = pytest.mark.parametrize('dtype', [np.float32, np.float64])
STATES = ('pos', 'vel', 'xpos', 'xquat', 'velocity', 'omega')


def _scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.asarray(values, dtype=kind)[None], count, axis=0)

    return dict(
        pos=batch([[.2, .35, .1], [1.8, -.1, .2], [-.1, .2, .3]]),
        vel=batch([[.1, -.2, .3], [.4, .1, 0], [-.1, 0, .2]]), mass=batch([.7, 1, .5]),
        fluid_density=batch([1.5, 2, 1.8]), valid=batch([1, 1, 1], bool),
        boundary_local=batch([[0, .25, 0], [.25, 0, .1], [-.2, -.1, .2]]),
        boundary_mass=batch([.3, .5, .2]), body_id=batch([1, 0, 0], int),
        boundary_valid=batch([1, 1, 1], bool), xpos=batch([[.1, 0, 0], [2, 0, .1]]),
        xquat=batch([[.5, .5, .5, .5], [.8, 0, 0, .6]]),
        velocity=batch([[.2, .3, 0], [-.1, .2, .1]]), omega=batch([[.5, -.4, .7], [0, .8, .3]]),
        body_mass=batch([2, 3]), inertia=batch([[[2, .2, 0], [.2, 3, .1], [0, .1, 4]], np.eye(3)]),
        fixed=batch([0, 0], bool), kinematic=batch([0, 0], bool),
        pair=batch([[1, 0], [0, 1], [2, 1], [0, 2], [0, 1], [1, 2]], int),
        pair_valid=batch([1] * 6, bool), smoothing_length=1.25, reference_density=1.9,
        pressure_coefficient=.8, viscosity=.35, dt=np.linspace(.02, .05, count, dtype=dtype),
    )


def _reference(data):
    fields = {key: np.asarray(value, np.float64) if np.asarray(value).dtype.kind == 'f' else value
              for key, value in data.items()}
    result = {key: fields[key].copy() for key in STATES}
    for target, names in [('pos', ('pressure_force', 'viscosity_force')),
                          ('boundary_local', ('boundary_pos', 'boundary_vel', 'reaction')),
                          ('xpos', ('body_force', 'body_torque')), ('mass', ('boundary_density',))]:
        for name in names:
            result[name] = np.zeros_like(fields[target])
    mass = fields['mass']
    result['bad_mass'] = fields['valid'] & ((mass <= 0) | ~np.isfinite(mass))
    active = fields['valid'] & ~result['bad_mass']
    radius = fields['smoothing_length']
    kernel = 315 / (64 * np.pi * radius**9)
    rotations = np.empty((*fields['body_mass'].shape, 3, 3))
    for index in np.ndindex(fields['body_mass'].shape):
        mujoco.mju_quat2Mat(rotations[index].ravel(), fields['xquat'][index])
    for env, sample in zip(*np.nonzero(fields['boundary_valid']), strict=True):
        body = env, fields['body_id'][env, sample]
        offset = rotations[body] @ fields['boundary_local'][env, sample]
        result['boundary_pos'][env, sample] = fields['xpos'][body] + offset
        result['boundary_vel'][env, sample] = fields['velocity'][body] + np.cross(fields['omega'][body], offset)

    edges = []
    for env, slot in zip(*np.nonzero(fields['pair_valid']), strict=True):
        particle, sample = fields['pair'][env, slot]
        fluid, point = (env, particle), (env, sample)
        if not active[fluid] or not fields['boundary_valid'][point]:
            continue
        delta = fields['pos'][fluid] - result['boundary_pos'][point]
        distance = np.linalg.norm(delta)
        if distance < radius:
            weight = fields['boundary_mass'][point]
            result['boundary_density'][fluid] += weight * kernel * (radius**2 - distance**2)**3
            edges.append((fluid, point, delta, distance, weight))
    result['density'] = np.where(active, fields['fluid_density'] + result['boundary_density'], 0)
    result['pressure'] = np.where(active, fields['pressure_coefficient'] * (
        result['density'] - fields['reference_density']), 0)
    for fluid, point, delta, distance, weight in edges:
        factor = mass[fluid] * weight / result['density'][fluid]**2
        normal = 12 * kernel * (radius**2 - distance**2)**2 * result['pressure'][fluid] * factor * delta
        speed = result['boundary_vel'][point] - fields['vel'][fluid]
        drag = 45 * fields['viscosity'] * factor * (radius - distance) / (np.pi * radius**6) * speed
        result['pressure_force'][fluid] += normal
        result['viscosity_force'][fluid] += drag
        load = -normal - drag
        result['reaction'][point] += load
        body = point[0], fields['body_id'][point]
        result['body_force'][body] += load
        result['body_torque'][body] += np.cross(result['boundary_pos'][point] - fields['xpos'][body], load)
    result['force'] = result['pressure_force'] + result['viscosity_force']
    for index in zip(*np.nonzero(active), strict=True):
        step = fields['dt'][index[0]]
        result['vel'][index] += step * result['force'][index] / mass[index]
        result['pos'][index] += step * result['vel'][index]
    for index in np.ndindex(fields['body_mass'].shape):
        if fields['fixed'][index] or fields['kinematic'][index] or not fields['body_mass'][index]:
            continue
        step = fields['dt'][index[0]]
        result['velocity'][index] += step * result['body_force'][index] / fields['body_mass'][index]
        result['xpos'][index] += step * result['velocity'][index]
        rotation = rotations[index]
        world = rotation @ fields['inertia'][index] @ rotation.T
        spin = fields['omega'][index]
        rhs = result['body_torque'][index] - np.cross(spin, world @ spin)
        result['omega'][index] += step * np.linalg.solve(world, rhs)
        mujoco.mju_quatIntegrate(result['xquat'][index], rotation.T @ result['omega'][index], step)
    return result


def _check(actual, expected, dtype, name):
    assert actual.dtype == dtype and actual.shape == expected.shape
    error = np.abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.max(ratio) <= 1, (name, np.max(ratio))


def _verify(data):
    expected = _reference(data)
    result = sph_rigid_coupling(**data)
    for key, value in expected.items():
        if key == 'bad_mass':
            np.testing.assert_array_equal(result[key], value, strict=True)
        else:
            _check(result[key], value, data['pos'].dtype, key)
    return result


@dtypes
@pytest.mark.parametrize('mode', ['pressure', 'rotation', 'both'])
def test_exchange(dtype, mode):
    data = _scene(dtype)
    if mode == 'pressure':
        data['viscosity'] = 0
    if mode == 'rotation':
        data['pressure_coefficient'] = 0
        data['velocity'].fill(0)
        data['vel'].fill(0)
    before = {key: np.copy(value) for key, value in data.items()}
    result = _verify(data)
    assert np.all(np.linalg.norm(result['body_force'], axis=-1) > 0)
    for key in data:
        np.testing.assert_array_equal(data[key], before[key])


@dtypes
@pytest.mark.parametrize('samples', [1, 2])
def test_eccentric_couple(dtype, samples):
    data = _scene(dtype)
    data['xquat'][0, 0] = [1, 0, 0, 0]
    data['xpos'].fill(0)
    data['velocity'].fill(0)
    data['omega'].fill(0)
    data['body_id'].fill(0)
    data['boundary_local'][0, :2] = [[.5, 0, 0], [-.5, 0, 0]]
    data['pos'][0, :2] = data['boundary_local'][0, :2]
    data['vel'][0, :2] = [[0, 1, 0], [0, -1, 0]]
    data['pair'][0, :2] = [[0, 0], [1, 1]]
    data['pair_valid'][0, samples:] = False
    for key in ('boundary_mass', 'mass', 'fluid_density'):
        data[key].fill(1)
    data.update(smoothing_length=1., viscosity=1.)
    result = _verify(data)
    load = 45 / np.pi / (1 + 315 / (64 * np.pi))**2
    _check(result['body_torque'][0, 0], np.array([0, 0, samples * .5 * load]), dtype, 'moment')
    _check(result['body_force'][0, 0], np.array([0, (2 - samples) * load, 0]), dtype, 'load')
    if samples == 2:
        np.testing.assert_array_equal(result['body_force'], 0)


@dtypes
@pytest.mark.parametrize('support', ['fixed', 'kinematic', 'body_mass'])
def test_support(dtype, support):
    data = _scene(dtype)
    data[support][0, 0] = support != 'body_mass'
    data['inertia'][0, 0] = 0
    result = _verify(data)
    assert np.any(result['body_torque'][0, 0])
    for key in STATES[2:]:
        np.testing.assert_array_equal(result[key][0, 0], data[key][0, 0])


@dtypes
@pytest.mark.parametrize('withdraw', [False, True])
def test_two_steps(dtype, withdraw):
    data = _scene(dtype)
    first = _verify(data)
    data.update({key: first[key] for key in STATES})
    if withdraw:
        data['pos'] += 5
    second = _verify(data)
    assert not np.array_equal(first['boundary_vel'], second['boundary_vel'])
    if withdraw:
        for key in ('reaction', 'force', 'body_force', 'body_torque', 'boundary_density'):
            np.testing.assert_array_equal(second[key], 0)
        for key in ('vel', 'velocity'):
            np.testing.assert_array_equal(second[key], first[key])


@dtypes
def test_padding(dtype):
    data = _scene(dtype)
    data['pair_valid'][0, 0] = False
    data['pair'][0, 0] = [-8, 990]
    data['boundary_valid'][0, 2] = False
    data['body_id'][0, 2] = -1
    data['boundary_local'][0, 2] = np.nan
    data['boundary_mass'][0, 2] = np.nan
    data['valid'][0, 1] = False
    data['mass'][0, 2] = 0
    result = _verify(data)
    for key in ('pos', 'vel'):
        np.testing.assert_array_equal(result[key][0, 1:], data[key][0, 1:])
    for key in ('reaction', 'boundary_pos', 'boundary_vel'):
        np.testing.assert_array_equal(result[key][0, 2], 0)


@dtypes
def test_mixed_isolation(dtype):
    data = _scene(dtype, 129)
    data['body_id'][2::4, 2] = 1
    data['xpos'][2::4, 1, 0] = .5
    data['fixed'][::3, 1] = True
    data['pair_valid'][1::4] = False
    data['omega'][:, 0, 1] = np.linspace(-1, 1, 129)
    data['pos'][::5, 2] += 3
    before = _verify(data)
    data['vel'][128, 0, 1] += 1
    after = _verify(data)
    for key in before:
        np.testing.assert_array_equal(after[key][:128], before[key][:128])
    for key in (*STATES[2:], 'body_force', 'body_torque'):
        np.testing.assert_array_equal(after[key][128, 1], before[key][128, 1])
        assert np.any(after[key][128, 0] != before[key][128, 0])


@dtypes
def test_linear_momentum(dtype):
    data = _scene(dtype, 7)
    expected = _reference(data)
    result = sph_rigid_coupling(**data)
    residual = np.zeros((len(data['pos']), 3))
    scale = np.ones_like(residual)
    for key, mass in [('vel', 'mass'), ('velocity', 'body_mass')]:
        weights = data[mass].astype(float)[..., None]
        residual += (weights * (result[key].astype(float) - data[key])).sum(axis=1)
        scale += (weights * (np.abs(expected[key]) + np.abs(data[key]))).sum(axis=1)
    ratio = np.abs(residual) / (16 * np.finfo(dtype).eps * scale)
    assert np.max(ratio) <= 1
    assert np.any(result['velocity'] != data['velocity'])


@dtypes
@pytest.mark.parametrize('owner', [-1, 2])
def test_invalid_owner(dtype, owner):
    data = _scene(dtype)
    data['body_id'][0, 1] = owner
    with pytest.raises(ValueError, match='body_id'):
        sph_rigid_coupling(**data)


CASES = ('exchange', 'eccentric', 'couple', 'mixed', 'next', 'withdraw', 'isolation', 'padding')
LIMIT = 16 * float(np.finfo(np.float32).eps)


def _compare(actual, expected, frame):
    assert actual.keys() == expected.keys()
    for name, ref in expected.items():
        result = actual[name]
        assert result.shape == ref.shape and result.dtype == ref.dtype
        for classify in (np.isnan, np.isposinf, np.isneginf):
            assert_array_equal(classify(result), classify(ref))
        finite = np.isfinite(ref)
        error = np.zeros(ref.shape, float)
        error[finite] = abs(result[finite].astype(float) - ref[finite])
        fraction = error / (LIMIT * (1 + abs(ref.astype(float))))
        index = tuple(map(int, np.unravel_index(error.argmax(), ref.shape)))
        assert np.all(fraction[finite] <= 1), (name, index, result[index], ref[index])
    assert_array_equal(actual['bad_mass'], expected['bad_mass'], strict=True)
    frozen = ~frame['valid'] | expected['bad_mass']
    prescribed = frame['fixed'] | frame['kinematic'] | (frame['body_mass'] == 0)
    for name in STATES:
        mask = frozen if name in ('pos', 'vel') else prescribed
        assert_array_equal(actual[name][mask], frame[name][mask])
    for name in ('boundary_pos', 'boundary_vel', 'reaction'):
        assert_array_equal(actual[name][~frame['boundary_valid']], 0)


def _step(leaf, frame, launch):
    from neuron_sim.coupling.sph_rigid.sph_rigid_coupling import kernel
    from neuron_sim.runtime import conv as _conv

    expected = numpy_ref(**frame)
    assert set(leaf.reads) == set(frame) and tuple(expected) == leaf.writes
    assert leaf.instructions['DMA'] == len(frame) + len(expected)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    batches = []

    def checked(program, *inputs):
        assert program is leaf
        width = 128 * leaf.G
        env = np.arange(width) + len(batches) * width
        env[env >= len(frame['pos'])] = 0
        for name, array in zip(leaf.reads, inputs, strict=True):
            source = np.asarray(frame[name], dtype=array.dtype)
            raw = source[env].reshape(array.shape) if source.ndim else np.full_like(array, source)
            assert_array_equal(array, raw, strict=True)
        outputs = launch(leaf, *inputs)
        batches.append(outputs)
        for name, output in zip(leaf.writes, outputs, strict=True):
            if name == 'bad_mass':
                assert output.dtype == np.int32
                assert_array_equal(output.reshape(width, -1), expected[name][env])
            else:
                assert output.dtype == np.float32
        return outputs

    result = kernel.execute(leaf, kernel.bind(**frame), checked)
    assert len(batches) == (len(frame['pos']) + 128 * leaf.G - 1) // (128 * leaf.G)
    for name, tiles in zip(leaf.writes, zip(*batches, strict=True), strict=True):
        raw = np.concatenate(tiles).reshape(-1, *expected[name].shape[1:])
        assert_array_equal(result[name], raw[:len(frame['pos'])])
    _compare(result, expected, frame)
    return result


def _couple(frame, samples):
    for name in ('xpos', 'velocity', 'omega', 'body_id'):
        frame[name].fill(0)
    frame['xquat'][0, 0] = [1, 0, 0, 0]
    frame['boundary_local'][0, :2] = [[.5, 0, 0], [-.5, 0, 0]]
    frame['pos'][0, :2] = frame['boundary_local'][0, :2]
    frame['vel'][0, :2] = [[0, 1, 0], [0, -1, 0]]
    frame['pair'][0, :2] = [[0, 0], [1, 1]]
    frame['pair_valid'][0, samples:] = False
    for name in ('boundary_mass', 'mass', 'fluid_density'):
        frame[name].fill(1)
    frame.update(smoothing_length=1., viscosity=1.)


def exercise(case, launch, count=None, group=1):
    from neuron_sim.coupling.sph_rigid.sph_rigid_coupling import kernel

    frame = _scene(np.float32, count or {'mixed': 129, 'isolation': 7}.get(case, 1))
    leaf = kernel.build(3, 3, 2, 6, G=group)
    if case in ('eccentric', 'couple'):
        samples = 1 if case == 'eccentric' else 2
        _couple(frame, samples)
        result = _step(leaf, frame, launch)
        load = 45 / np.pi / (1 + 315 / (64 * np.pi))**2
        torque = samples * .5 * load
        assert abs(float(result['body_torque'][0, 0, 2]) - torque) <= LIMIT * (1 + torque)
        if samples == 2:
            assert_array_equal(result['body_force'], 0)
            assert np.all(result['reaction'][0, :2, 1] != 0)
        return
    if case == 'mixed':
        frame['body_id'][2::4, 2] = 1
        frame['xpos'][2::4, 1, 0] = .5
        frame['fixed'][::3, 1] = True
        frame['kinematic'][1::5, 0] = True
        frame['body_mass'][3::7, 0] = 0
        frame['pair_valid'][1::4] = False
        frame['omega'][:, 0, 1] = np.linspace(-1, 1, len(frame['pos']))
        frame['xquat'][::2, 1] = [.6, 0, .8, 0]
        frame['mass'][127, 1] = np.nan
        frame['pair'][-1, 0] = [2, 2]
    if case == 'padding':
        frame['pair_valid'][0, 0] = False
        frame['pair'][0, 0] = [-8, 990]
        frame['boundary_valid'][0, 2] = False
        frame['body_id'][0, 2] = -1
        frame['boundary_local'][0, 2] = np.nan
        frame['boundary_mass'][0, 2] = np.nan
        frame['valid'][0, 1] = False
        frame['mass'][0, 2] = 0
    first = _step(leaf, frame, launch)
    if case == 'exchange':
        for name in STATES:
            assert np.any(first[name] != frame[name]), name
    if case == 'isolation':
        frame['mass'][3] = [np.nan, np.inf, -1]
        second = _step(leaf, frame, launch)
        for name in first:
            assert_array_equal(first[name][np.arange(7) != 3], second[name][np.arange(7) != 3])
        assert_array_equal(second['bad_mass'][3], True)
        assert_array_equal(second['body_force'][3], 0)
    if case in ('next', 'withdraw'):
        frame.update({name: first[name] for name in STATES})
        if case == 'withdraw':
            frame['pos'] = frame['pos'] + 5
        else:
            frame['body_id'][0, 2] = 1
            frame['pair'][0, 3] = [1, 2]
            frame['fixed'][0, 0] = True
        second = _step(leaf, frame, launch)
        assert np.any(first['boundary_vel'] != second['boundary_vel'])
        if case == 'withdraw':
            for name in ('reaction', 'force', 'body_force', 'body_torque', 'boundary_density'):
                assert np.any(first[name])
                assert_array_equal(second[name], 0)
            for name in ('vel', 'velocity'):
                assert_array_equal(second[name], first[name])


def _simulate(leaf, *inputs):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return leaf.simulate_batch(*inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulated(case):
    exercise(case, _simulate)


@pytest.mark.simulator
def test_wide_tail():
    exercise('mixed', _simulate, count=2049, group=16)


@pytest.mark.simulator
def test_empty_slots():
    from neuron_sim.coupling.sph_rigid.sph_rigid_coupling import kernel
    from tests.support import kernel_contract_checks as _testing

    frame = _scene(np.float32)
    for name in ('pair', 'pair_valid'):
        frame[name] = frame[name][:, :0]
    with _testing.simulator_only():
        result = kernel.run(**frame)
    _compare(result, numpy_ref(**frame), frame)
    assert_array_equal(result['body_torque'], 0)


@pytest.mark.compiled
@pytest.mark.parametrize('case', (*CASES, 'wide_tail'))
def test_compiled(case, tmp_path):
    from nki import _config

    compile_trn2 = compiled.namespace()['compile_trn2']
    serial = count()

    def launch(leaf, *inputs):
        folder = tmp_path / str(next(serial))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            path, outputs = compile_trn2(leaf.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path) == folder / 'kernel.neff' and Path(path).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        compiled = report['instructions']
        for engine in ('DMA', 'Tensor', 'Scalar', 'GpSimd'):
            assert compiled[engine] == leaf.instructions[engine]
        assert 0 <= leaf.instructions['Vector'] - compiled['Vector'] <= 1
        assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak
        for name, source in zip(leaf.reads, inputs, strict=True):
            assert_array_equal(np.load(folder / 'sg00' / f'{name}.npy'), source, strict=True)
        for index, output in enumerate(outputs):
            assert_array_equal(np.load(folder / 'sg00' / f'output_{index}-birsim.npy'), output, strict=True)
        return outputs

    if case == 'wide_tail':
        exercise('mixed', launch, count=2049, group=16)
    else:
        exercise(case, launch)
