"""Closed-form heat balances for moving SPH walls, then the kernel against the reference.

The kernel cases compare dynamic thermal boundary frames on both NKI verification levels.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_wall_heat.reference import ADIABATIC, FINITE, FIXED, sph_wall_heat


@pytest.fixture(params=[np.float64, np.float32])
def case(request):
    dtype = request.param
    return dict(pos=np.zeros((1, 1, 3), dtype), temperature=np.array([[8]], dtype),
                heat_capacity=np.array([[3]], dtype), volume=np.array([[.5]], dtype), valid=np.array([[True]]),
                boundary_pos=np.array([[[.5, 0, 0]]], dtype), boundary_volume=np.array([[.25]], dtype),
                boundary_valid=np.array([[True]]), wall_id=np.array([[0]]), wall_temperature=np.array([[20]], dtype),
                wall_capacity=np.array([[5]], dtype), wall_conductivity=np.array([[2]], dtype),
                wall_mode=np.array([[FINITE]]), wall_valid=np.array([[True]]), pair=np.array([[[0, 0]]]),
                pair_valid=np.array([[True]]), smoothing_length=1., dt=.125)


@pytest.fixture(scope='module')
def check():
    maxima = {}

    def compare(actual, expected, scale=None):
        reference = np.asarray(expected, np.float64)
        assert actual.shape == reference.shape
        magnitude = abs(reference) if scale is None else scale
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(actual.dtype).eps * (1 + magnitude))
        assert np.all(ratio <= 1), (actual, reference, ratio)
        maxima[actual.dtype.name] = max(maxima.get(actual.dtype.name, 0), ratio.max(initial=0))

    yield compare


def advance(case, check):
    before = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    result = sph_wall_heat(**case)
    for key, value in before.items():
        np.testing.assert_array_equal(case[key], value)
    for value in result.values():
        assert value.dtype == case['pos'].dtype
    for key, heat, capacity in [('temperature', 'fluid_heat', 'heat_capacity'),
                                ('wall_temperature', 'wall_heat', 'wall_capacity')]:
        old = case[key].astype(float)
        new = result[key].astype(float)
        change = result[heat].astype(float)
        if key == 'wall_temperature':
            change = np.where(case['wall_mode'] == FINITE, change, 0)
        static = change == 0
        np.testing.assert_array_equal(result[key][static], case[key][static])
        stored = ((new - old) * case[capacity]).astype(case['pos'].dtype)
        check(stored, change, abs(old * case[capacity]) + abs(old * case[capacity] + change))
    return result


@pytest.mark.parametrize('mode', [FINITE, FIXED])
def test_two_capacity_and_reservoir(case, check, mode):
    case['wall_mode'][:] = mode
    inverse_wall = 1 / 5 if mode == FINITE else 0
    conductance = 45 / (8 * math.pi)
    for _ in range(8):
        fluid = case['temperature'].item()
        wall = case['wall_temperature'].item()
        ledger = case['external_heat'].item() if 'external_heat' in case else 0
        decay = 1 - conductance * case['dt'] * (1 / 3 + inverse_wall)
        remaining = (wall - fluid) * decay
        energy = (wall - fluid - remaining) / (1 / 3 + inverse_wall)
        result = advance(case, check)
        check(result['ghost_temperature'], [[2 * wall - fluid]])
        check(result['pair_heat'], [[energy]])
        check(result['fluid_heat'], [[energy]])
        check(result['wall_heat'], [[-energy]])
        check(result['temperature'], [[fluid + energy / 3]])
        check(result['wall_temperature'], [[wall - energy * inverse_wall]])
        check(result['external_heat'], [[ledger - energy if mode == FIXED else 0]])
        for key in ('temperature', 'wall_temperature', 'external_heat'):
            case[key] = result[key]


def test_motion_and_switches(case, check):
    case['wall_mode'][:] = FIXED
    for distance, switch in [(1.5, None), (.25, None), (.25, 'wall_valid'), (.375, 'valid'),
                             (.5, 'boundary_valid'), (.5, 'pair_valid'), (.75, None), (1.25, None), (0, None)]:
        case['boundary_pos'][0, 0] = [0, 0, distance]
        if switch:
            case[switch][:] = False
        fluid = case['temperature'].item()
        old = case['external_heat'].item() if 'external_heat' in case else 0
        result = advance(case, check)
        active = not switch and distance < 1
        energy = (20 - fluid) * (1 - distance) * 45 / (32 * math.pi) if active else 0
        check(result['temperature'], [[fluid + energy / 3]])
        check(result['external_heat'], [[old - energy]])
        check(result['fluid_heat'], [[energy]])
        check(result['wall_heat'], [[-energy]])
        check(result['ghost_temperature'], [[40 - fluid if active else 0]])
        if not active:
            for key in ('ghost_temperature', 'pair_heat', 'fluid_heat', 'wall_heat'):
                np.testing.assert_array_equal(result[key], 0)
            np.testing.assert_array_equal(result['external_heat'], [[old]])
        case.update(temperature=result['temperature'], external_heat=result['external_heat'])
        if switch:
            case[switch][:] = True


@pytest.mark.parametrize('mode', [ADIABATIC, FIXED, FINITE])
def test_shared_sample(case, check, mode):
    dtype = case['pos'].dtype
    case.update(pos=np.array([[[0, 0, 0], [.5, .25, 0]]], dtype), volume=np.array([[.5, 1]], dtype),
                valid=np.ones((1, 2), bool), temperature=np.array([[8, 32]], dtype),
                heat_capacity=np.array([[3, 4]], dtype), wall_mode=np.array([[mode]]),
                pair=np.array([[[1, 0], [0, 0], [99, -1]]]), pair_valid=np.array([[True, True, False]]))
    result = advance(case, check)
    ghost = 26 if mode == ADIABATIC else 14
    unit = 0 if mode == ADIABATIC else 45 / (64 * math.pi)
    cold, hot = 3 * unit, -27 * unit
    np.testing.assert_array_equal(result['ghost_temperature'], [[ghost]])
    check(result['pair_heat'], [[hot, cold, 0]])
    check(result['fluid_heat'], [[cold, hot]])
    check(result['temperature'], [[8 + cold / 3, 32 + hot / 4]])
    check(result['wall_heat'], [[24 * unit]])
    check(result['wall_temperature'], [[20 + 24 * unit / 5 if mode == FINITE else 20]])
    check(result['external_heat'], [[24 * unit if mode == FIXED else 0]])
    if mode == ADIABATIC:
        for key in ('pair_heat', 'fluid_heat', 'wall_heat', 'external_heat'):
            np.testing.assert_array_equal(result[key], 0)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_sandwich_wall_identity(case, check, count):
    dtype = case['pos'].dtype
    for key, value in case.items():
        if isinstance(value, np.ndarray):
            case[key] = np.repeat(value, count, axis=0)
    index = np.arange(count)
    case.update(boundary_pos=np.tile(np.array([[[-.25, 0, 0], [.5, 0, 0], [0, -.75, 0]]], dtype), (count, 1, 1)),
                boundary_volume=np.full((count, 3), .25, dtype), boundary_valid=np.ones((count, 3), bool),
                wall_id=np.tile([1, 0, 1], (count, 1)), wall_temperature=np.tile(np.array([4, 16], dtype), (count, 1)),
                wall_capacity=np.tile(np.array([5, 7], dtype), (count, 1)),
                wall_conductivity=np.tile(np.array([2, 1], dtype), (count, 1)), wall_valid=np.ones((count, 2), bool),
                wall_mode=np.tile([FIXED, FINITE], (count, 1)), external_heat=np.full((count, 2), 3, dtype),
                pair=np.tile([[[0, 2], [0, 1], [0, 0], [0, 1]]], (count, 1, 1)),
                pair_valid=np.ones((count, 4), bool), dt=((index + 1) / 2048).astype(dtype))
    case['temperature'][:, 0] += (index % 9) / 4
    case['wall_valid'][:, 1] = index % 5 != 2
    result = advance(case, check)
    fluid = case['temperature'][:, 0].astype(float)
    unit = case['dt'].astype(float) * 45 / (8 * math.pi)
    warm = unit * (16 - fluid) * (index % 5 != 2)
    cool = unit * (4 - fluid)
    net = warm + 2 * cool
    check(result['pair_heat'], np.column_stack((warm / 4, cool, .75 * warm, cool)))
    check(result['wall_heat'], np.column_stack((-2 * cool, -warm)))
    check(result['fluid_heat'], net[:, None], (abs(warm) + 2 * abs(cool))[:, None])
    check(result['temperature'], (fluid + net / 3)[:, None])
    check(result['wall_temperature'], np.column_stack((np.full(count, 4), 16 - warm / 7)))
    check(result['external_heat'], np.column_stack((3 - 2 * cool, np.full(count, 3))))
    mirror = np.where(index % 5 != 2, 32 - fluid, 0)
    np.testing.assert_array_equal(result['ghost_temperature'], np.column_stack((mirror, 8 - fluid, mirror)))


def test_reassigned_sample(case, check):
    dtype = case['pos'].dtype
    case.update(smoothing_length=2., wall_temperature=np.array([[2, 18]], dtype),
                wall_mode=np.array([[FINITE, FIXED]]), wall_valid=np.ones((1, 2), bool),
                wall_conductivity=np.array([[1, 3]], dtype), wall_capacity=np.array([[4, 0]], dtype),
                external_heat=np.array([[2, -1]], dtype))
    case['boundary_pos'][0, 0] = [.75, 0, 1]
    for owner in (1, 0, 1):
        case['wall_id'][:] = owner
        fluid = case['temperature'].item()
        cold, hot = case['wall_temperature'][0].astype(float)
        ledger = case['external_heat'][0, 1].item()
        delta = 3 * (hot - fluid) if owner else cold - fluid
        energy = 45 * .75 * delta / (math.pi * 64 * 8 * 8)
        result = advance(case, check)
        check(result['fluid_heat'], [[energy]])
        check(result['wall_heat'], [[0, -energy] if owner else [-energy, 0]])
        check(result['temperature'], [[fluid + energy / 3]])
        check(result['wall_temperature'], [[cold if owner else cold - energy / 4, hot]])
        check(result['external_heat'], [[2, ledger - energy if owner else ledger]])
        assert result['wall_heat'][0, 1 - owner] == 0
        for key in ('temperature', 'wall_temperature', 'external_heat'):
            case[key] = result[key]


@pytest.mark.parametrize('path', ['empty', 'zero_dt', 'insulated', 'equilibrium'])
def test_no_exchange(case, check, path):
    if path == 'empty':
        case.update(pair=np.empty((1, 0, 2), int), pair_valid=np.empty((1, 0), bool))
    elif path == 'zero_dt':
        case['dt'] = 0
    elif path == 'insulated':
        case['wall_conductivity'][:] = 0
    else:
        case['temperature'][:] = case['wall_temperature'][:] = 11.7
    result = advance(case, check)
    for key in ('pair_heat', 'fluid_heat', 'wall_heat', 'external_heat'):
        np.testing.assert_array_equal(result[key], 0)
    if path == 'empty':
        np.testing.assert_array_equal(result['ghost_temperature'], 0)


@pytest.mark.parametrize('owner', [-1, 1])
def test_bad_wall_identity(case, owner):
    case['wall_id'][:] = owner
    with pytest.raises(ValueError, match='wall_id'):
        sph_wall_heat(**case)
    case['boundary_valid'][:] = False
    np.testing.assert_array_equal(sph_wall_heat(**case)['wall_heat'], 0)


STATE = ('temperature', 'wall_temperature', 'external_heat')


def _frame(count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], count, axis=0)

    index = np.arange(count)
    frame = dict(pos=batch([[0, 0, 0], [.25, .125, 0]]), temperature=batch([9, 23]),
                 heat_capacity=batch([3, 7]), volume=batch([.5, .375]), valid=batch([1, 1], bool),
                 boundary_pos=batch([[.25, 0, .125], [-.375, 0, 0], [0, 0, 0]]),
                 boundary_volume=batch([.125, .25, .375]), boundary_valid=batch([1, 1, 1], bool),
                 wall_id=batch([1, 0, 1], np.int32), wall_temperature=batch([4, 29]),
                 wall_capacity=batch([0, 5]), wall_conductivity=batch([2, 1]),
                 wall_mode=batch([FIXED, FINITE], np.int32), wall_valid=batch([1, 1], bool),
                 pair=batch([[0, 0], [1, 0], [0, 1], [0, 2], [0, 1], [-9, 99]], np.int32),
                 pair_valid=batch([1, 1, 1, 1, 1, 0], bool), smoothing_length=1.,
                 dt=((index % 17 + 1) / 1024).astype(np.float32), external_heat=batch([2, -3]))
    frame['temperature'][:, 0] += index / 256
    frame['wall_valid'][:, 1] = index % 7 != 3
    frame['valid'][:, 1] = index % 5 != 1
    frame['pair'][index % 3 == 2, 2, 0] = 1
    frame['wall_id'][index % 4 == 1, 2] = 0
    return frame


def _compiled(frame, folder, group):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_wall_heat import kernel as device
    from tests.support import compiled

    compiler = compiled.fresh()
    kernel, data, counts = device._prepare(**frame, G=group)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, count, output in zip(kernel.writes, counts, outputs, strict=True):
            assert output.shape == (128, group, max(count, 1), 1)
            chunks[name].append(output.reshape(128 * group, -1)[:, :count])
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def _check(frame, actual, expected, steps):
    assert actual.keys() == expected.keys()
    sums = {name: np.zeros_like(expected[name], dtype=np.float64) for name in ('fluid_heat', 'wall_heat')}
    env, slot = np.nonzero(expected['pair_heat'])
    particle, sample = frame['pair'][env, slot].T
    terms = np.abs(expected['pair_heat'][env, slot].astype(np.float64))
    np.add.at(sums['fluid_heat'], (env, particle), terms)
    np.add.at(sums['wall_heat'], (env, frame['wall_id'][env, sample]), terms)
    for name, reference in expected.items():
        value = actual[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        unchanged = reference == 0
        if name in STATE:
            unchanged |= reference == frame.get(name, 0.)
        np.testing.assert_array_equal(value[unchanged].view(np.uint32), reference[unchanged].view(np.uint32))
        error = np.abs(np.subtract(value.astype(np.float64), reference, where=finite,
                                   out=np.zeros_like(reference, dtype=np.float64)))
        scale = sums.get(name, np.abs(reference.astype(np.float64))) + 1
        bound = 16 * np.finfo(np.float32).eps * scale * (steps if name in sums else 1)
        ratio = np.divide(error, bound, out=np.zeros_like(error), where=finite)
        worst = np.unravel_index(ratio.argmax(), ratio.shape) if ratio.size else ()
        assert ratio.max(initial=0) <= 1, (name, worst, value[worst], reference[worst])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,group', [
    ('adiabatic', 1, 1), ('fixed', 7, 1), ('finite', 7, 2), ('sandwich', 129, 1),
    ('empty', 7, 1), ('masked', 129, 2), ('moving', 7, 1), ('isolation', 7, 2),
])
def test_wall_heat(level, case, count, group, tmp_path, monkeypatch):
    from neuron_sim.sph.boundary.sph_wall_heat import kernel as device
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    frame = _frame(count)
    if case == 'adiabatic':
        frame['wall_mode'][:] = ADIABATIC
        del frame['external_heat']
    elif case == 'fixed':
        frame['wall_mode'][:] = FIXED
        frame['dt'] = .015625
    elif case == 'finite':
        frame['wall_mode'][:] = FINITE
        frame['wall_capacity'][:, 0] = 6
        frame['smoothing_length'] = 1.25
    elif case == 'empty':
        frame['pair'] = frame['pair'][:, :0]
        frame['pair_valid'] = frame['pair_valid'][:, :0]
    elif case == 'masked':
        frame['boundary_valid'][::2, 0] = False
        frame['wall_id'][::2, 0] = -17
        frame['boundary_volume'][::2, 0] = np.nan
        frame['boundary_pos'][1::2] += 2
        frame['dt'][::5] = 0
        frame['wall_conductivity'][::3, 1] = 0
    elif case == 'isolation':
        frame['temperature'][0, 1] = np.nan
        frame['temperature'][1, 1] = np.inf
        frame['temperature'][2] = 4
        frame['boundary_pos'][4, 1] = [1., 0., 0.]
        frame['pair_valid'][5, :] = False
    reference_frame = frame.copy()
    for step in range(3 if case == 'moving' else 1):
        if step == 1:
            frame['boundary_pos'][:, :, 2] += 2
        elif step == 2:
            frame['boundary_pos'][:, :, 2] -= 2.25
            frame['wall_id'][:] = 1 - frame['wall_id']
            frame['wall_valid'][:, 1] = True
            frame['pair'][:, 1] = [1, 2]
        expected = sph_wall_heat(**reference_frame)
        if level == 'nki':
            with _testing.simulator_only():
                actual = device.sph_wall_heat(**frame, G=group)
        else:
            actual = _compiled(frame, tmp_path / str(step), group)
        _check(reference_frame, actual, expected, step + 1)
        if case == 'sandwich':
            assert actual['wall_heat'][0, 0] > 0 > actual['wall_heat'][0, 1]
            assert actual['temperature'][128, 0] != actual['temperature'][0, 0]
        if case == 'moving':
            assert bool(np.any(actual['pair_heat'])) == (step != 1)
        for name in STATE:
            frame[name], reference_frame[name] = actual[name], expected[name]
