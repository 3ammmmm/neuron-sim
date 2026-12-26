"""Closed-form affine fields, force work and thermal balance, then identical mechanical frames exercised in NKI
and the trn2 instruction simulator.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_damping_heat.reference import fem_damping_heat
from neuron_sim.fem.thermal.fem_damping_heat.reference import fem_damping_heat as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.max(error / bound)
    assert ratio <= 1


def _reference_frame(dtype, count=1):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2], [4, 5, 6]], dtype)
    current = np.broadcast_to(reference, (count, *reference.shape)).copy()
    return dict(reference=reference, tets=np.array([[0, 1, 2, 3], [2, 0, 1, 4]]), current=current,
                velocity=current.copy(), bulk=np.array([2, 3], dtype), shear=np.array([3, 1], dtype),
                conversion=np.array([0.25, 0.75], dtype), nodal_capacity=np.array([1, 2, 3, 4, 5, 0], dtype),
                temperature=np.arange(count * 6, dtype=dtype).reshape(count, 6) / 8, dt=0.5)


@pytest.mark.parametrize('motion', ['rest', 'translation', 'spin'])
def test_rigid_on_stretched_frame(dtype, motion):
    args = _reference_frame(dtype)
    current = args['current'] @ np.array([[1, 0.5, 0], [0, 2, 0.25], [0, 0, 1]], dtype)
    args['current'] = current + 4
    args['velocity'][:] = 0 if motion == 'rest' else [2, -1, 3]
    if motion == 'spin':
        args['velocity'] += np.cross(np.array([1, -2, 3], dtype), args['current'])
    result = fem_damping_heat(**args)
    for field in result[1:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, args['temperature'])


@pytest.mark.parametrize('fraction', [0, 0.25, 1])
def test_pure_shear(dtype, fraction):
    args = _reference_frame(dtype)
    args['velocity'][:] = 0
    args['velocity'][0, 2, 0] = 2
    result = fem_damping_heat(**{**args, 'conversion': fraction, 'valid': [True, False]})
    np.testing.assert_array_equal(result.strain_rate[0, 0], [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.element_force[0, 0], [[2, 1, 0], [0, -1, 0], [-2, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.dissipation_power, [[4, 0]])
    np.testing.assert_array_equal(result.dissipated_work, [[2, 0]])
    np.testing.assert_array_equal(result.unconverted, [[2 * (1 - fraction), 0]])
    np.testing.assert_array_equal(result.nodal_heat, [[fraction / 2] * 4 + [0, 0]])
    if not fraction:
        np.testing.assert_array_equal(result.temperature, args['temperature'])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_affine_balance(dtype, count):
    args = _reference_frame(dtype, count)
    index = np.arange(count)
    stretch = np.array([[1.25, 0.5, 0], [0, 0.75, -0.25], [0.25, 0, 1]], dtype)
    slope = np.array([[0.5, -0.25, 0.5], [0.75, 0, 0.25], [0, -0.5, 0.25]], dtype)
    speed = ((index + 1) / 128).astype(dtype)
    args['current'] = args['current'] @ stretch.T + 2
    args['velocity'] = (args['velocity'] @ slope.T) * speed[:, None, None] - 1
    args['dt'] = np.linspace(0.1, 0.7, count, dtype=dtype)
    valid = np.column_stack((index % 4 != 1, index % 5 != 2))
    args['valid'] = valid
    args['conversion'] = np.column_stack((0.3 + speed / 4, 0.8 - speed / 3)).astype(dtype)
    for value in args.values():
        value.flags.writeable = False
    result = fem_damping_heat(**args)
    np.testing.assert_array_equal(result.valid, valid)

    plus = stretch.astype(float) + slope
    minus = stretch.astype(float) - slope
    rate = (plus.T @ plus - minus.T @ minus) / 4
    expected_rate = rate * (valid * speed.astype(float)[:, None])[..., None, None]
    _reference_check(result.strain_rate, expected_rate, dtype)
    gradients = np.array([[[-0.5, -1, -1], [0.5, 0, 0], [0, 1, 0], [0, 0, 1]],
                          [[0, 1, 0], [-0.5, -1, 0.5], [0.5, 0, 0], [0, 0, -0.5]]])
    local = np.zeros((count, 2, 4, 3))
    nodal = np.zeros((count, 6, 3))
    power = np.zeros((count, 2))
    for elem, volume in enumerate([1 / 3, 2 / 3]):
        bulk = float(args['bulk'][elem])
        shear = float(args['shear'][elem])
        stress = 2 * shear * rate + (bulk - 2 * shear / 3) * rate.trace() * np.eye(3)
        factor = valid[:, elem] * speed.astype(float)
        local[:, elem] = -volume * factor[:, None, None] * (gradients[elem] @ stress @ stretch.T)
        nodal[:, args['tets'][elem]] += local[:, elem]
        power[:, elem] = volume * factor**2 * np.sum(stress * rate)
    _reference_check(result.element_force, local, dtype)
    _reference_check(result.nodal_force, nodal, dtype)
    _reference_check(result.dissipation_power, power, dtype)
    velocity = args['velocity'].astype(float)
    mechanical = -np.sum(result.nodal_force * args['velocity'], axis=(1, 2))
    _reference_check(mechanical, power.sum(axis=1), dtype, np.abs(nodal * velocity).sum(axis=(1, 2)))
    work = power * args['dt'][:, None]
    heat = work * args['conversion']
    shared = heat.sum(axis=1) / 4
    deposited = np.column_stack([shared, shared, shared, heat / 4, np.zeros(count)])
    _reference_check(result.dissipated_work, work, dtype)
    _reference_check(result.element_heat, heat, dtype)
    _reference_check(result.unconverted, work - heat, dtype)
    _reference_check(result.nodal_heat, deposited, dtype)
    expected = args['temperature'].astype(float)
    expected[:, :5] += deposited[:, :5] / args['nodal_capacity'][:5]
    _reference_check(result.temperature, expected, dtype)
    unchanged = deposited == 0
    np.testing.assert_array_equal(result.temperature[unchanged], args['temperature'][unchanged])
    for field in (result.strain_rate, result.element_force, result.dissipation_power, result.dissipated_work,
                  result.element_heat, result.unconverted):
        np.testing.assert_array_equal(field[~valid], 0)


@pytest.mark.parametrize('case', ['masked', 'degenerate', 'empty'])
def test_inactive_slots(dtype, case):
    args = _reference_frame(dtype)
    if case == 'empty':
        for key in ('tets', 'bulk', 'shear', 'conversion'):
            args[key] = args[key][:0]
    elif case == 'masked':
        args['valid'] = False
    else:
        args['tets'][:, 3] = 0
    args['velocity'][:] = np.nan
    args['bulk'][:] = np.nan
    args['conversion'][:] = np.nan
    with np.errstate(all='raise'):
        result = fem_damping_heat(**args)
    for field in result[:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, args['temperature'])


def test_piecewise_shear_with_degenerate_slot(dtype):
    args = _reference_frame(dtype, 2)
    args['tets'] = np.array([[0, 1, 2, 3], [0, 1, 1, 5], [2, 0, 1, 4]])
    args['bulk'] = [2, np.nan, 3]
    args['shear'] = [3, np.nan, 6]
    args['conversion'] = [0.5, np.nan, 0.25]
    args['velocity'][:] = 0
    args['velocity'][:, 3, 0] = 2
    args['velocity'][:, 4, 1] = 2
    args['velocity'][:, 5] = np.nan
    args['velocity'][1, 3] = np.nan
    args['valid'] = [[True, True, True], [False, True, True]]
    args['nodal_capacity'] = np.array([[1, 2, 4, 8, 16, 0], [2, 4, 8, 0, 1, 0]], dtype)
    with np.errstate(all='raise'):
        result = fem_damping_heat(**args)
    np.testing.assert_array_equal(result.valid, [[True, False, True], [False, False, True]])
    np.testing.assert_array_equal(result.dissipated_work, [[2, 0, 2], [0, 0, 2]])
    np.testing.assert_array_equal(result.unconverted, [[1, 0, 1.5], [0, 0, 1.5]])
    deposited = np.array([[0.375] * 3 + [0.25, 0.125, 0], [0.125] * 3 + [0, 0.125, 0]])
    np.testing.assert_array_equal(result.nodal_heat, deposited)
    gained = (result.temperature - args['temperature']) * args['nodal_capacity']
    np.testing.assert_array_equal(gained, deposited)
    np.testing.assert_array_equal(gained.sum(axis=1) + result.unconverted.sum(axis=1), [4, 2])


def test_dilation_zero_step(dtype):
    args = _reference_frame(dtype)
    args['dt'] = 0
    result = fem_damping_heat(**args)
    np.testing.assert_array_equal(result.dissipation_power, [[6, 18]])
    for field in result[5:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, args['temperature'])


@pytest.mark.parametrize(('key', 'value'), [('conversion', -0.1), ('conversion', 1.1), ('bulk', -1),
                                           ('shear', np.inf), ('dt', -1), ('nodal_capacity', 0)])
def test_invalid_inputs(dtype, key, value):
    args = _reference_frame(dtype)
    args[key] = value
    with pytest.raises(ValueError):
        fem_damping_heat(**args)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, 0, -2], [1, 1, 0]], np.float32)
TETS = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]])
VOLUME = np.array([1 / 6, 1 / 3, 0], np.float32)
BOUND = 16 * np.finfo(np.float32).eps


def _kernel_frame(case, count):
    rng = np.random.default_rng(141)
    current = np.broadcast_to(REFERENCE, (count, *REFERENCE.shape)).copy()
    velocity = np.zeros_like(current)
    index = np.arange(count)
    valid = np.ones((count, 3), bool)
    fraction = np.broadcast_to(np.array([.5, .75, np.nan], np.float32), valid.shape).copy()
    density = rng.uniform(.5, 4, valid.shape).astype(np.float32)
    temperature = rng.uniform(-1, 2, current.shape[:2]).astype(np.float32)
    temperature[:, 5] = -0.
    step = np.linspace(.125, .375, count, dtype=np.float32)
    if case == 'translation':
        velocity[:] = [3, 5, -2]
    elif case == 'spin':
        current[:, :, 0] += current[:, :, 2] * .25
        velocity[:] = np.cross([0, 0, 2], current) + [1, 0, 3]
    elif case == 'shear':
        velocity[:, :, 0] = 2 * current[:, :, 1]
        valid[:, 1] = False
        density[:] = 3
        temperature[:, :4] = 0
    elif case == 'dilation':
        velocity[:] = current
        fraction[:, :2] = 1
    else:
        current += rng.normal(0, .1, current.shape).astype(np.float32)
        velocity[:] = rng.normal(0, .25, current.shape)
        if case == 'shared':
            velocity[:, 4] += [1, -2, 0]
            fraction[:, 1] = 0
        elif case == 'masked':
            valid[:, 0] = index % 2 == 0
            valid[:, 1] = index % 3 == 0
            velocity[~valid[:, 0], 3] = np.nan
            current[~valid[:, 1], 4] = np.inf
            fraction[~valid] = np.nan
            density[~valid] = np.nan
        elif case == 'bad':
            velocity[2, 3, 0] = np.nan
            current[4, 4, 1] = np.inf
        elif case == 'tail':
            valid[:, 1] = index % 3 != 1
            step[::9] = 0
            velocity[-1, 3] = [2, -1, .5]
    return dict(current=current, velocity=velocity, bulk=np.array([2, .5, np.nan], np.float32),
                shear=np.array([3, 1, np.nan], np.float32), conversion=fraction, density=density,
                temperature=temperature, dt=step, valid=valid)


def _lumped(frame):
    """Arguments of the kernel and the reference: the per-volume density lumped to (env, node) on active tets."""
    args = frame.copy()
    active = frame['valid'] & (VOLUME > 0)
    storage = np.where(active, args.pop('density'), 0) * VOLUME
    capacity = np.zeros_like(frame['temperature'])
    np.add.at(capacity, (slice(None), TETS), storage[..., None] / 4)
    return {**args, 'nodal_capacity': capacity}


def _reference(frame):
    args = _lumped(frame)
    expected = numpy_ref(REFERENCE, TETS, **args)
    bad = ~np.isfinite(expected.dissipation_power).all(axis=1)
    return {**expected._asdict(), 'nodal_capacity': args['nodal_capacity'], 'bad_state': bad}


def _execute(level, kernel, frame, tmp_path):
    from neuron_sim.runtime.conv import CAPACITY

    args = _lumped(frame)
    data = kernel.frame(**args)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    if level == 'nki':
        return kernel.run(**args)._asdict()
    compiler = compiled.namespace()
    chunks = []
    for batch, inputs in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        counts = compiler['instruction_counts'](folder)
        assert Path(neff).stat().st_size and counts['TENSOR_TENSOR'] and counts['TENSOR_REDUCE']
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    result = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        raw = np.concatenate(parts)
        assert raw.shape[:2] == (128 * len(chunks), kernel.G)
        tail = {'strain_rate': (3, 3, 3), 'element_force': (3, 4, 3), 'nodal_force': (6, 3),
                'bad_state': (), 'temperature': (6,), 'nodal_capacity': (6,), 'nodal_heat': (6,)}.get(name, (3,))
        value = raw.reshape(-1, *tail)[:data.nenv]
        if name in ('valid', 'bad_state'):
            assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
            value = value.astype(bool)
        result[name] = value
    return result


def _kernel_check(actual, expected, frame):
    assert actual.keys() == expected.keys()
    peak = (0., '', ())
    for name, ref in expected.items():
        value = actual[name]
        assert value.dtype == ref.dtype and value.shape == ref.shape
        if ref.dtype == bool:
            np.testing.assert_array_equal(value, ref)
            continue
        assert ref.dtype == np.float32
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(value), predicate(ref), err_msg=name)
        finite = np.isfinite(ref)
        scale = np.abs(ref.astype(np.float64))
        if name == 'nodal_force':
            scale.fill(0)
            np.add.at(scale, (slice(None), TETS), np.abs(expected['element_force'].astype(np.float64)))
        error = np.zeros_like(scale)
        error[finite] = np.abs(value[finite].astype(np.float64) - ref[finite]) / (1 + scale[finite]) / BOUND
        location = tuple(map(int, np.unravel_index(error.argmax(), error.shape)))
        peak = max(peak, (float(error.max()), name, location))
        assert error.max() <= 1, (name, location, error.max())
    cold = ~(expected['nodal_heat'] > 0)
    np.testing.assert_array_equal(actual['temperature'][cold].view('u4'), frame['temperature'][cold].view('u4'))
    inactive = ~expected['valid']
    for name in ('strain_rate', 'element_force', 'dissipation_power', 'dissipated_work', 'element_heat', 'unconverted'):
        np.testing.assert_array_equal(actual[name][inactive].view('u4'), 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('translation', 1), ('spin', 7), ('shear', 1), ('dilation', 7),
                                        ('shared', 7), ('switch', 7), ('masked', 7), ('bad', 7), ('tail', 129),
                                        ('replay', 129)])
def test_frame(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_damping_heat import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    kernel = device.build(REFERENCE, TETS, G=2 if case == 'replay' else 1)
    frame = _kernel_frame(case, count)
    with np.errstate(invalid='ignore'):
        expected = _reference(frame)
        actual = _execute(level, kernel, frame, tmp_path / 'before')
        _kernel_check(actual, expected, frame)
    if case in ('translation', 'spin'):
        for name in ('strain_rate', 'nodal_force', 'dissipation_power', 'nodal_heat'):
            np.testing.assert_array_equal(actual[name], 0)
    elif case == 'shear':
        assert actual['strain_rate'][0, 0, 0, 1] == 1
        assert actual['dissipation_power'][0, 0] == 2
        assert np.all(np.abs(actual['temperature'][0, :4] - .25) <= BOUND * 1.25)
    elif case == 'bad':
        np.testing.assert_array_equal(np.flatnonzero(actual['bad_state']), [2, 4])
    elif case == 'shared':
        assert (actual['nodal_capacity'][:, 0] > actual['nodal_capacity'][:, 3]).all()
        np.testing.assert_array_equal(actual['nodal_heat'][:, 0], actual['nodal_heat'][:, 3])
    elif case == 'switch':
        frame['conversion'][:, :2] = [0, 1]
        after = _execute(level, kernel, frame, tmp_path / 'after')
        _kernel_check(after, _reference(frame), frame)
        np.testing.assert_array_equal(after['dissipated_work'], actual['dissipated_work'])
        np.testing.assert_array_equal(after['element_heat'][:, 0], 0)
        np.testing.assert_array_equal(after['unconverted'][:, 1], 0)
        assert (after['temperature'][:, 3] != actual['temperature'][:, 3]).all()
    elif case == 'tail':
        assert actual['element_heat'][-1, 0] > 0 == actual['element_heat'][0, 0]
    elif case == 'replay':
        frame['valid'][-1, 1] = False
        frame['velocity'][-1, 3] += [1, 0, 0]
        frame['density'][-1, 0] *= 2
        after = _execute(level, kernel, frame, tmp_path / 'after')
        _kernel_check(after, _reference(frame), frame)
        for name in actual:
            np.testing.assert_array_equal(after[name][:-1], actual[name][:-1])
        assert after['nodal_capacity'][-1, 4] == 0 < actual['nodal_capacity'][-1, 4]
        assert after['dissipated_work'][-1, 0] != actual['dissipated_work'][-1, 0]


@pytest.mark.simulator
@pytest.mark.parametrize('capacity', [np.float32(2), np.arange(1, 7, dtype=np.float32)],
                         ids=['scalar', 'per-node'])
def test_frame_takes_lumped_capacity(capacity, monkeypatch):
    """The kernel takes the same lumped nodal capacity as the reference, as a scalar or one value per node."""
    from neuron_sim.fem.thermal.fem_damping_heat import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    kernel = device.build(REFERENCE, TETS)
    args = {**_lumped(_kernel_frame('shared', 7)), 'nodal_capacity': capacity}
    with np.errstate(invalid='ignore'):
        expected = numpy_ref(REFERENCE, TETS, **args)
        actual = kernel.run(**args)
    shape = args['temperature'].shape
    np.testing.assert_array_equal(actual.nodal_capacity, np.broadcast_to(capacity, shape))
    assert np.any(expected.nodal_heat > 0)
    for name in ('nodal_heat', 'temperature'):
        ref = getattr(expected, name).astype(np.float64)
        error = np.abs(getattr(actual, name) - ref) / (1 + np.abs(ref))
        assert error.max() <= BOUND, name
