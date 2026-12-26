"""Directed scalar reference and interface geometry checks for binary SPH.

Exercise the same raw particle and neighbor frames on both simulators.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_multiphase.reference import sph_multiphase
from neuron_sim.sph.boundary.sph_multiphase.reference import sph_multiphase as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def scene(dtype, points, labels, environments=1):
    pos = np.tile(np.asarray(points, dtype).reshape(-1, 3), (environments, 1, 1))
    mass = np.ones(pos.shape[:2], dtype)
    pair = np.tile(np.stack(np.triu_indices(len(labels), 1), axis=-1), (environments, 1, 1))
    return dict(pos=pos, vel=np.zeros_like(pos), mass=mass, density=mass.copy(), valid=mass.astype(bool),
                material=np.tile(np.asarray(labels, np.uint8), (environments, 1)), pair=pair,
                pair_valid=np.ones(pair.shape[:2], bool), smoothing_length=1, pair_coefficient=0.375,
                dt=0.125, gradient_threshold=0.01)


def reference(data):
    """Visit both directions independently, accumulating scalar components in float64."""
    pos = data['pos'].astype(float)
    vel = data['vel'].astype(float)
    mass = data['mass'].astype(float)
    density = data['density'].astype(float)
    gradient = np.zeros_like(pos)
    normal = np.zeros_like(pos)
    force = np.zeros_like(pos)
    pair_force = np.zeros((*data['pair'].shape, 3))
    interface = np.zeros_like(mass, bool)
    gradient_sum = np.zeros_like(pos)
    force_sum = np.zeros_like(pos)
    radius = float(data['smoothing_length'])
    scale = (1890 / (64 * math.pi)) / (radius**4 * radius)
    for env, frame in enumerate(pos):
        labels = data['material'][env].astype(int)
        volume = {}
        for index, point in enumerate(frame):
            weight, rho = mass[env, index], density[env, index]
            if (data['valid'][env, index] and 0 < weight < math.inf and 0 < rho < math.inf
                    and np.isfinite(point).all() and np.isfinite(vel[env, index]).all()):
                volume[index] = weight / rho
        rows = []
        for slot, endpoints in enumerate(data['pair'][env]):
            if not data['pair_valid'][env, slot] or any(index not in volume for index in endpoints):
                continue
            for side, center in enumerate(endpoints):
                other = endpoints[1 - side]
                offset = [frame[other, axis] - frame[center, axis] for axis in range(3)]
                fraction = sum(value * value for value in offset) / (radius * radius)
                if fraction >= 1 or labels[other] == labels[center]:
                    continue
                slope = scale * (1 - fraction) * (1 - fraction)
                derivative = [slope * value for value in offset]
                rows.append((slot, side, center, other, derivative))
                for axis, value in enumerate(derivative):
                    term = volume[other] * (labels[other] - labels[center]) * value
                    gradient[env, center, axis] += term
                    gradient_sum[env, center, axis] += abs(term)
        for index, vector in enumerate(gradient[env]):
            length = math.sqrt(sum(value * value for value in vector))
            if length > data['gradient_threshold']:
                interface[env, index] = True
                normal[env, index] = [value / length for value in vector]
        for slot, side, center, other, derivative in rows:
            if not (interface[env, center] and interface[env, other]):
                continue
            alignment = 0.0
            for axis in range(3):
                component = normal[env, center, axis] + normal[env, other, axis]
                alignment += component * component
            pressure = data['pair_coefficient'] * (volume[center] * volume[other]) * (alignment / 4)
            for axis, value in enumerate(derivative):
                term = -pressure * value
                pair_force[env, slot, side, axis] = term
                force[env, center, axis] += term
                force_sum[env, center, axis] += abs(term)
        step = np.broadcast_to(data['dt'], (len(pos),))[env]
        for index in volume:
            for axis in range(3):
                vel[env, index, axis] += step * (force[env, index, axis] / mass[env, index])
    expected = dict(gradient=gradient, normal=normal, interface=interface, pair_force=pair_force, force=force, vel=vel)
    return expected, dict(gradient=gradient_sum, force=force_sum)


def check(data):
    expected, sums = reference(data)
    actual = sph_multiphase(**data)
    assert actual.keys() == expected.keys()
    if data['pos'].dtype == np.float32:
        threshold = data['gradient_threshold']
        lengths = np.linalg.norm(expected['gradient'], axis=-1)
        near = np.count_nonzero(abs(lengths - threshold) < 16 * np.finfo(np.float32).eps * (threshold + 1))
        assert near <= 0.01 * lengths.size
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape
        assert value.dtype == (np.bool_ if name == 'interface' else data['pos'].dtype)
        if value.dtype != np.float32:
            np.testing.assert_array_equal(value, target)
            continue
        bound = 16 * np.finfo(np.float32).eps * (1 + sums.get(name, np.abs(target)))
        ratio = np.abs(value.astype(float) - target) / bound
        assert np.all(ratio <= 1), name
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])
    fixed = np.all(expected['force'] == 0, axis=-1) | (np.asarray(data['dt']).reshape(-1, 1) == 0)
    np.testing.assert_array_equal(actual['vel'][fixed], data['vel'][fixed])
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_flat_same_phase_filter(dtype):
    data = scene(dtype, [[-0.25, 0, 0], [-0.25, 0.5, 0], [0.25, 0, 0], [0.25, 0.5, 0]], [0, 0, 1, 1])
    data['pair_valid'][0, [2, 3]] = False
    result = check(data)
    np.testing.assert_array_equal(result['normal'][0], [[1, 0, 0]] * 4)
    np.testing.assert_array_equal(result['pair_force'][0, [0, 5]], 0)
    assert np.all(result['force'][0, :2, 0] < 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_single_phase(dtype):
    data = scene(dtype, [[0, 0, 0], [0.25, 0, 0], [0, 0.25, 0]], [1, 1, 1])
    data['vel'].fill(0.5)
    result = check(data)
    for name in ('gradient', 'normal', 'interface', 'pair_force', 'force'):
        np.testing.assert_array_equal(result[name], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [0, 1, 2])
def test_empty_neighborhood(dtype, count):
    data = scene(dtype, [[0, 0, 0]] * count, list(range(count)))
    data['pair'].fill(-99)
    data['pair_valid'].fill(False)
    assert not check(data)['interface'].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('distance', [0, 1, 1.25])
def test_zero_kernel_gradient(dtype, distance):
    data = scene(dtype, [[0, 0, 0], [distance, 0, 0]], [0, 1])
    with np.errstate(all='raise'):
        assert not check(data)['interface'].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_curved_shell_and_cancellation(dtype):
    points = [[0, 0, 0]] + [[sign * 0.5 * value for value in axis] for axis in np.eye(3) for sign in (-1, 1)]
    data = scene(dtype, points, [0] + [1] * 6)
    result = check(data)
    np.testing.assert_array_equal(result['normal'][0], np.asarray(points) * 2)
    np.testing.assert_array_equal(result['force'], 0)
    data['pos'][0, 0] = [0.125, -0.125, 0]
    shifted = check(data)
    assert shifted['interface'].all() and shifted['force'].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mass_and_threshold(dtype):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0]], [1, 0])
    data['mass'][0] = [2, 0.5]
    data['density'][0] = [1, 2]
    result = check(data)
    np.testing.assert_array_equal(result['vel'][0, 1], -4 * result['vel'][0, 0])
    data['gradient_threshold'] = 1
    limited = check(data)
    np.testing.assert_array_equal(limited['interface'], [[False, True]])
    np.testing.assert_array_equal(limited['pair_force'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_swap_and_zero_coefficient(dtype):
    data = scene(dtype, [[0, 0, 0], [0.25, 0.5, 0], [-0.25, 0, 0.25]], [0, 1, 1])
    before = check(data)
    data['material'] = 1 - data['material']
    after = check(data)
    for name in ('normal', 'gradient'):
        np.testing.assert_array_equal(after[name], -before[name])
    for name in ('interface', 'pair_force', 'force', 'vel'):
        np.testing.assert_array_equal(after[name], before[name])
    data['pair_coefficient'] = 0
    zero = check(data)
    np.testing.assert_array_equal(zero['normal'], after['normal'])
    np.testing.assert_array_equal(zero['pair_force'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('environments', [1, 7, 129])
def test_two_steps(dtype, environments):
    rng = np.random.default_rng(1701)
    data = scene(dtype, np.zeros((6, 3)), [0, 1, 0, 1, 0, 1], environments)
    for name, low, high in [('pos', -0.45, 0.45), ('vel', -1, 1), ('mass', 0.25, 2), ('density', 1, 3)]:
        data[name][:] = rng.uniform(low, high, data[name].shape)
    data['dt'] = np.linspace(0.015625, 0, environments, dtype=dtype)
    data['smoothing_length'] = 0.875
    data['pair'][:, ::2] = data['pair'][:, ::2, ::-1].copy()
    original = data['vel'].copy()
    first_ref, _ = reference(data)
    first = check(data)
    np.testing.assert_array_equal(data['vel'], original)
    data['vel'] = first['vel']
    data['pos'] += data['dt'][:, None, None] * data['vel']
    data['material'][:, 0] = 1
    second = check(data)
    np.testing.assert_array_equal(second['pair_force'][:, 0], 0)
    assert not np.array_equal(first['gradient'], second['gradient'])
    second_ref, _ = reference(dict(data, vel=first_ref['vel']))
    if dtype == np.float32:
        terms = abs(original.astype(float)) + abs(first_ref['vel'] - original)
        terms += abs(second_ref['vel'] - first_ref['vel'])
        ratio = abs(second['vel'] - second_ref['vel']) / (16 * np.finfo(dtype).eps * 2 * (terms + 1))
        assert np.all(ratio <= 1)
    else:
        np.testing.assert_array_equal(second['vel'], second_ref['vel'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_and_repeated_slots(dtype):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0, 0, -0.5]], [0, 1, 1, 1, 1])
    data['pair'][0, -1] = [1, 0]
    data['mass'][0, 2] = 0
    data['density'][0, 3] = np.nan
    data['valid'][0, 4] = False
    data['material'][0, 4] = 255
    with np.errstate(all='raise'):
        result = check(data)
    np.testing.assert_array_equal(result['force'][0, 0], 2 * result['pair_force'][0, 0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('field', 'value'), [('pair', [[[1, 1]]]), ('pair', [[[-1, 1]]]), ('pair', [[[0, 2]]]),
                                              ('material', [[0, 2]]), ('pair_coefficient', -1), ('dt', np.inf),
                                              ('gradient_threshold', -1), ('smoothing_length', 0)])
def test_invalid_input(dtype, field, value):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0]], [0, 1])
    data[field] = value
    with pytest.raises(ValueError):
        sph_multiphase(**data)


CASES = ('curved', 'single', 'unequal', 'coincident', 'cutoff', 'inactive', 'invalid', 'duplicate',
         'threshold', 'zero_pressure', 'zero_dt', 'empty', 'reversed', 'tail', 'switch', 'continuous')
BOUND = 16 * np.finfo(np.float32).eps


def _frame(case):
    count = 129 if case == 'tail' else 1 if case in ('curved', 'empty', 'cutoff') else 7
    pos = np.tile(np.array([[0, 0, 0], [.3, .2, 0], [.1, -.3, .2], [-.4, .1, -.2]], np.float32), (count, 1, 1))
    pos[:, 1, 2] = np.arange(count) / 512
    mass = np.ones(pos.shape[:2], np.float32)
    frame = dict(pos=pos, vel=pos * .25, mass=mass, density=mass.copy(), valid=np.ones_like(mass, bool),
                 material=np.tile([0, 1, 1, 0], (count, 1)), smoothing_length=1.125, pair_coefficient=.45,
                 dt=np.linspace(.05, .15, count, dtype=np.float32), gradient_threshold=.01,
                 pair=np.tile([[0, 1], [2, 0], [1, 3], [2, 3], [1, 2]], (count, 1, 1)),
                 pair_valid=np.ones((count, 5), bool))
    if case == 'curved':
        frame['gradient_threshold'] = 0.
    elif case == 'single':
        frame['material'][:] = 1
    elif case in ('unequal', 'continuous', 'threshold'):
        mass[:] = [.4, 1.7, .75, 1.2]
        frame['density'][:] = [1.3, .8, 1.5, 1.1]
        if case == 'threshold':
            frame['gradient_threshold'] = 1.76
    elif case == 'coincident':
        pos[:, 1] = pos[:, 0]
    elif case == 'cutoff':
        pos[:, 1] = [1.125, 0, 0]
        pos[:, 3] *= 5
    elif case == 'inactive':
        frame['pair_valid'][:, 1:4] = False
        frame['pair'][:, 1:4] = [-123, 99999999]
        frame['pair_valid'][0] = False
    elif case == 'invalid':
        mass[0, 1] = 0
        frame['density'][1, 0] = -1
        pos[2, 2, 1] = np.nan
        frame['vel'][3, 3, 0] = np.inf
        frame['valid'][4, 1] = False
        frame['material'][4, 1] = -7
        mass[5, 2] = np.inf
        frame['density'][6, 3] = np.nan
    elif case == 'duplicate':
        frame['pair'][:, 4] = [0, 1]
    elif case == 'zero_pressure':
        frame['pair_coefficient'] = 0
    elif case == 'zero_dt':
        frame['dt'][:] = 0
    elif case == 'empty':
        frame['pair'] = frame['pair'][:, :0]
        frame['pair_valid'] = frame['pair_valid'][:, :0]
    elif case == 'reversed':
        frame['pair'] = frame['pair'][:, :, ::-1]
    elif case == 'tail':
        frame['material'][1::2, 0] = 1
        frame['pair_valid'][::3, 2] = False
        frame['pair'][-1, 0] = [3, 2]
    return frame


def _compiled(kernel, args, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv

    folder.mkdir()
    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    return outputs


def _check(name, actual, expected):
    assert actual.shape == expected.shape
    if name == 'interface':
        np.testing.assert_array_equal(actual, expected.astype(np.int32), strict=True)
        return
    assert actual.dtype == expected.dtype == np.float32
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    np.testing.assert_array_equal(actual[expected == 0], 0)
    reference = expected[finite].astype(np.float64)
    error = np.abs(actual[finite] - reference)
    ratio = error / ((1 + np.abs(reference)) * BOUND)
    assert np.all(ratio <= 1), (name, ratio.max())


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_multiphase(level, case, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_multiphase import kernel as sph_multiphase

    frame = _frame(case)
    kernel, data = sph_multiphase.bind(**frame)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.writes == ('gradient', 'normal', 'interface', 'pair_force', 'force', 'vel')
    for step in range(2 if case in ('switch', 'continuous') else 1):
        if step and case == 'switch':
            frame['material'][:, 1] = 0
            frame['pair_valid'][::2, 1] = False
            frame['pair'][1::2, 4] = [2, 3]
        expected = numpy_ref(**frame)
        threshold = frame['gradient_threshold']
        lengths = np.linalg.norm(expected['gradient'], axis=-1)
        near = np.count_nonzero(np.abs(lengths - threshold) < BOUND * (threshold + 1))
        assert near <= .01 * lengths.size
        if case == 'threshold':
            assert expected['interface'].any() and not expected['interface'].all()
        velocities = []
        for batch, args in enumerate(kernel.batches(data)):
            if level == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                outputs = _compiled(kernel, args, tmp_path / f'{step}-{batch}')
            indices = np.arange(128) + 128 * batch
            indices[indices >= data.nenv] = 0
            for name, output in zip(kernel.writes, outputs, strict=True):
                target = expected[name][indices]
                if name == 'pair_force':
                    physical = output.reshape(128, -1, 2, 3)
                    np.testing.assert_array_equal(physical[:, target.shape[1]:], 0)
                    output = physical[:, :target.shape[1]]
                actual = output.reshape(target.shape)
                _check(name, actual, target)
                if name == 'vel':
                    unchanged = np.all(expected['force'][indices] == 0, axis=-1) | (data.dt[indices, None] == 0)
                    np.testing.assert_array_equal(actual[unchanged], data.vel[indices][unchanged])
                    velocities.append(actual)
        if case == 'continuous':
            data.vel = np.concatenate(velocities)[:data.nenv]
            frame['vel'] = expected['vel']
            data.pos = data.pos + data.vel * data.dt[:, None, None]
            frame['pos'] = frame['pos'] + frame['vel'] * frame['dt'][:, None, None]


@pytest.mark.simulator
def test_nki_array_entry():
    from neuron_sim.sph.boundary.sph_multiphase import kernel as sph_multiphase

    frame = _frame('tail')
    expected = numpy_ref(**frame)
    actual = sph_multiphase.sph_multiphase(**frame, G=2)
    assert actual.keys() == expected.keys()
    for name, result in actual.items():
        if name == 'interface':
            np.testing.assert_array_equal(result, expected[name], strict=True)
        else:
            _check(name, result, expected[name])
