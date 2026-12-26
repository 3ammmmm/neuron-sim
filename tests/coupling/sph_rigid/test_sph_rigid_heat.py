"""Closed-form checks of moving SPH thermal contacts.

Compare both NKI execution levels with the moving-boundary float32 reference.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.sph_rigid.sph_rigid_heat.reference import sph_rigid_heat
from neuron_sim.coupling.sph_rigid.sph_rigid_heat.reference import sph_rigid_heat as reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, particles=1, owners=(0,), slots=((0, 0),), count=1):
    bodies = max(owners) + 1
    fluid = np.ones((count, particles), dtype)
    solid = np.ones((count, bodies), dtype)
    samples = np.ones((count, len(owners)), dtype)
    pair = np.asarray(slots, np.int32).reshape(-1, 2)
    return dict(
        pos=np.zeros((*fluid.shape, 3), dtype), volume=fluid.copy(), temperature=2 * fluid,
        conductivity=fluid.copy(), heat_capacity=2 * fluid, valid=fluid.astype(bool),
        boundary_local=np.zeros((*samples.shape, 3), dtype), boundary_volume=samples * (np.pi / 45),
        boundary_valid=samples.astype(bool), body_id=np.tile(owners, (count, 1)),
        xpos=np.zeros((*solid.shape, 3), dtype), xquat=np.tile(np.array([1, 0, 0, 0], dtype), (count, bodies, 1)),
        body_temperature=8 * solid, body_conductivity=solid.copy(), body_heat_capacity=4 * solid,
        pair=np.tile(pair, (count, 1, 1)), pair_valid=np.ones((count, len(slots)), bool),
        smoothing_length=1, dt=0.5, fixed=np.zeros(solid.shape, bool),
    )


def close(actual, expected):
    expected = np.asarray(expected, np.float64)
    error = abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (abs(expected) + 1))
    assert np.all(ratio <= 1), ratio


def run(case):
    before = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = sph_rigid_heat(**case)
    for key, value in before.items():
        np.testing.assert_array_equal(case[key], value)
    shapes = dict(boundary_pos='boundary_local', pair_heat='pair_valid', heat='temperature',
                  body_heat='body_temperature', fixed_heat='body_temperature',
                  temperature='temperature', body_temperature='body_temperature')
    for key, source in shapes.items():
        assert result[key].dtype == case['pos'].dtype and result[key].shape == case[source].shape
    fixed = case['fixed']
    np.testing.assert_array_equal(result['body_temperature'][fixed], case['body_temperature'][fixed])
    np.testing.assert_array_equal(result['fixed_heat'], np.where(fixed, result['body_heat'], 0))
    terms = [result['fixed_heat'].astype(float)]
    for prefix in ('', 'body_'):
        name = prefix + 'temperature'
        capacity = case[prefix + 'heat_capacity'].astype(float)
        unchanged = result[prefix + 'heat'] == 0
        np.testing.assert_array_equal(result[name][unchanged], case[name][unchanged])
        for sign, state in ((1, result), (-1, case)):
            terms.append(sign * np.where(unchanged, 0, capacity) * np.where(unchanged, 0, state[name]))
    energy = np.concatenate(terms, axis=1)
    ratio = abs(energy.sum(1)) / (16 * np.finfo(case['pos'].dtype).eps * (abs(energy).sum(1) + 1))
    assert np.all(ratio <= 1), ratio
    return result


@pytest.mark.parametrize('step', [0.25, 4])
@pytest.mark.parametrize('reverse', [False, True])
def test_two_capacities(dtype, step, reverse):
    case = scene(dtype)
    case['dt'] = step
    if reverse:
        case['temperature'][:] = 14
    result = run(case)
    start = 14 if reverse else 2
    equilibrium = (2 * start + 4 * 8) / 6
    heat = (8 - start) * step if step < 1 else 2 * (equilibrium - start)
    close(result['pair_heat'], heat)
    close(result['heat'], heat)
    close(result['body_heat'], -heat)
    close(result['temperature'], start + heat / 2)
    close(result['body_temperature'], 8 - heat / 4)


def test_shared_body(dtype):
    case = scene(dtype, 3, (0, 0), ((0, 0), (1, 0), (2, 1)))
    case['dt'] = 8
    result = run(case)
    equilibrium = (6 * 2 + 4 * 8) / 10
    close(result['temperature'], equilibrium)
    close(result['body_temperature'], equilibrium)
    close(result['body_heat'], 4 * (equilibrium - 8))
    close(result['pair_heat'], 2 * (equilibrium - 2))


def test_bad_slots_do_not_consume_capacity(dtype):
    case = scene(dtype, 2, (0, 0), ((0, 0), (0, 1), (1, 0)))
    case['dt'] = 16
    case['boundary_volume'][0, 1] = np.nan
    case['heat_capacity'][0, 1] = -1
    result = run(case)
    np.testing.assert_array_equal(result['pair_heat'][:, 1:], 0)
    close(result['pair_heat'][:, 0], 8)
    close(result['temperature'], [[6, 2]])
    close(result['body_temperature'], 6)


def test_shared_particle_and_repeated_slots(dtype):
    case = scene(dtype, 1, (1, 0), ((0, 0), (0, 1), (0, 0)))
    case['dt'] = 4
    case['body_temperature'][:] = [-2, 10]
    case['body_heat_capacity'][:] = [4, 8]
    result = run(case)
    close(result['pair_heat'], [[32 / 7, -16 / 7, 32 / 7]])
    close(result['heat'], 48 / 7)
    close(result['body_heat'], [[16 / 7, -64 / 7]])
    close(result['temperature'], 2 + 24 / 7)
    close(result['body_temperature'], [[-2 + 4 / 7, 10 - 8 / 7]])


@pytest.mark.parametrize('step', [0.5, 10])
def test_fixed_reservoirs(dtype, step):
    case = scene(dtype, 3, (1, 2, 0), ((0, 0), (1, 2), (2, 1)))
    case['fixed'][:] = [True, True, False]
    case['body_temperature'][:] = [-2, 8, 8]
    case['dt'] = step
    result = run(case)
    supplied, absorbed = 6 * min(step, 2), 4 * min(step, 2)
    free = min(6 * step, 8)
    close(result['fixed_heat'], [[absorbed, -supplied, 0]])
    close(result['body_heat'], [[absorbed, -supplied, -free]])
    close(result['temperature'], [[2 + supplied / 2, 2 - absorbed / 2, 2 + free / 2]])
    close(result['body_temperature'], [[-2, 8, 8 - free / 4]])


def test_two_moving_steps(dtype):
    case = scene(dtype)
    case['boundary_local'][:] = [1, 0, 0]
    case['pos'][:] = [1, 1, 0]
    case['xpos'][:] = [0, 1, 0]
    first = run(case)
    close(first['boundary_pos'], [1, 1, 0])
    close(first['temperature'], 3.5)
    close(first['body_temperature'], 7.25)
    case.update(temperature=first['temperature'], body_temperature=first['body_temperature'])
    case['xquat'][:] = [0.5, 0.5, 0.5, 0.5]
    case['xpos'][:] = [1, 0, 0.5]
    second = run(case)
    close(second['boundary_pos'], [1, 1, 0.5])
    heat = (7.25 - 3.5) / 4
    close(second['pair_heat'], heat)
    close(second['temperature'], 3.5 + heat / 2)
    close(second['body_temperature'], 7.25 - heat / 4)


@pytest.mark.parametrize('mode', ['empty', 'padding', 'equal', 'zero_dt', 'insulated', 'cutoff', 'outside'])
def test_no_exchange(dtype, mode):
    case = scene(dtype, slots=() if mode == 'empty' else ((0, 0),))
    if mode == 'padding':
        case['pair_valid'][:] = False
        case['pair'][:] = [-1, 999]
    elif mode == 'equal':
        case['body_temperature'][:] = 2
    elif mode == 'zero_dt':
        case['dt'] = 0
    elif mode == 'insulated':
        case['body_conductivity'][:] = 0
    elif mode in ('cutoff', 'outside'):
        case['xpos'][:] = [1 if mode == 'cutoff' else 2, 0, 0]
    result = run(case)
    for name in ('heat', 'body_heat', 'fixed_heat', 'pair_heat'):
        np.testing.assert_array_equal(result[name], 0)


def test_mixed_batch(dtype):
    case = scene(dtype, 2, (1, 0), ((0, 0), (1, 1), (1, 0)), 129)
    row = np.arange(129)
    case['dt'] = (row + 1).astype(dtype) / 64
    case['smoothing_length'] = 2
    case['pos'][:, 0, 0] = row % 4 / 4
    case['pos'][:, 1, 0] = 4
    case['xpos'][:, 0, 0] = 4
    case['conductivity'][:, 0] = 3
    case['volume'][:, 0] = 2
    case['boundary_volume'][:, 0] = 4
    case['fixed'][::2, 1] = True
    case['temperature'][:, 0] = row / 32
    result = run(case)
    conductance = 1.5 * 8 * 45 * (2 - row % 4 / 4) / (64 * np.pi)
    cap = np.where(row % 2 == 0, 2, 4 / 3)
    first = np.minimum(conductance * (row + 1) / 64, cap) * (8 - row / 32)
    second = case['boundary_volume'][:, 1].astype(float) * 45 / np.pi * (row + 1) * 6 / 2048
    close(result['pair_heat'], np.column_stack((first, second, np.zeros(129))))
    close(result['heat'], np.column_stack((first, second)))
    close(result['body_heat'], np.column_stack((-second, -first)))
    close(result['temperature'], np.column_stack((row / 32 + first / 2, 2 + second / 2)))
    close(result['body_temperature'], np.column_stack((8 - second / 4, 8 - np.where(row % 2, first / 4, 0))))
    close(result['fixed_heat'][:, 1], np.where(row % 2, 0, -first))


def test_bad_inputs_are_local(dtype):
    case = scene(dtype, 2, (0, 1), ((0, 0), (1, 1)), 129)
    faults = [('pos', np.nan), ('volume', -1), ('temperature', np.inf), ('heat_capacity', 0),
              ('conductivity', np.nan), ('boundary_local', np.inf), ('boundary_volume', 0),
              ('xpos', np.nan), ('xquat', 0), ('body_conductivity', -1), ('body_temperature', np.nan),
              ('body_heat_capacity', np.inf), ('valid', False), ('boundary_valid', False)]
    case['body_id'][len(faults) - 1, 0] = -99
    for row, (field, value) in enumerate(faults):
        case[field][row, 0] = value
    result = run(case)
    expected = np.full((129, 2), 3.)
    expected[:len(faults), 0] = 0
    for name in ('pair_heat', 'heat', 'body_heat'):
        np.testing.assert_array_equal(result[name][:len(faults), 0], 0)
        close(result[name], -expected if name == 'body_heat' else expected)
    np.testing.assert_array_equal(result['boundary_pos'], 0)


@pytest.mark.parametrize(('field', 'bad'), [('dt', -1), ('smoothing_length', np.nan), ('body_id', [[1]]),
                                           ('pair', [[[-1, 0]]]), ('pair', [[[0, 1]]]), ('volume', [1])])
def test_invalid_contract(field, bad):
    case = scene(np.float64)
    case[field] = bad
    with pytest.raises(ValueError):
        sph_rigid_heat(**case)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.sph_rigid.sph_rigid_heat import kernel as sph_rigid_heat

    compiled = request.param == 'trn2'
    if compiled:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled_support.fresh()
    kernels = {}
    batches = 0

    def execute(case, expected=None):
        nonlocal batches
        candidate, data, shapes = sph_rigid_heat.prepare(**case)
        leaf = kernels.setdefault(candidate.shapes, candidate)
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        result = {name: np.empty(shape, np.float32) for name, shape in shapes.items()}
        for batch, args in enumerate(leaf.batches(data)):
            if compiled:
                folder = tmp_path / str(batches)
                folder.mkdir()
                neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                stats = compiler.instruction_counts(folder)
                assert stats['COPY_PREDICATED'] > 0 and stats['RECIPROCAL'] > 0
            else:
                outputs = leaf.simulate_batch(*args)
            batches += 1
            for name, value in zip(leaf.writes, outputs, strict=True):
                chunk = result[name][batch * 128:(batch + 1) * 128]
                assert value.dtype == np.float32 and value.shape[:2] == (128, 1)
                if chunk.size:
                    chunk[:] = value.reshape(128, *chunk.shape[1:])[:len(chunk)]
        _compare(result, reference(**case) if expected is None else expected, case)
        return result

    return execute


def _compare(result, expected, case):
    assert result.keys() == expected.keys()
    for name, target in expected.items():
        value = result[name]
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        scale = np.abs(target[finite].astype(float)) + 1
        ratio = np.abs(value[finite].astype(float) - target[finite]) / (16 * np.finfo(np.float32).eps * scale)
        assert (ratio <= 1).all(), (name, ratio.max())
        if name in ('temperature', 'body_temperature'):
            stationary = expected[name.replace('temperature', 'heat')] == 0
            if name == 'body_temperature':
                stationary |= case['fixed']
            np.testing.assert_array_equal(value[stationary].view(np.uint32), target[stationary].view(np.uint32))
        elif name.endswith('heat'):
            np.testing.assert_array_equal(value[target == 0], 0)


def test_shared_limit(launch):
    case = scene(np.float32, 3, (0, 0), ((0, 0), (1, 0), (2, 1)))
    case['dt'] = 8
    actual = launch(case)
    np.testing.assert_allclose(actual['temperature'], 4.4, rtol=16 * np.finfo(np.float32).eps)
    np.testing.assert_allclose(actual['body_temperature'], 4.4, rtol=16 * np.finfo(np.float32).eps)


def test_rotated_support(launch):
    case = scene(np.float32, count=7)
    case['boundary_local'][:] = [1, 0, 0]
    case['xquat'][::2] = [.5, .5, .5, .5]
    case['xpos'][:, 0, 2] = np.arange(7) / 4
    case['pos'][:] = [0, 1, 0]
    actual = launch(case)
    np.testing.assert_array_equal(actual['boundary_pos'][0, 0], [0, 1, 0])
    assert actual['pair_heat'][0, 0] > 0
    np.testing.assert_array_equal(actual['pair_heat'][3:], 0)


def test_isothermal(launch):
    case = scene(np.float32, count=7)
    case['body_temperature'][:] = case['temperature']
    np.testing.assert_array_equal(launch(case)['pair_heat'], 0)


def test_fixed_reverse_and_duplicates(launch):
    case = scene(np.float32, 2, (1, 0), ((0, 0), (0, 1), (0, 0), (1, 1)), 7)
    case['fixed'][:, 0] = True
    case['body_temperature'][:] = [-2, 10]
    case['body_heat_capacity'][:] = [4, 8]
    case['dt'] = np.arange(7, dtype=np.float32)
    actual = launch(case)
    assert (actual['fixed_heat'][1:, 0] > 0).all()
    np.testing.assert_array_equal(actual['pair_heat'][:, 0], actual['pair_heat'][:, 2])


def test_empty(launch):
    case = scene(np.float32, slots=())
    case['xpos'][:] = [1, 2, 3]
    actual = launch(case)
    assert actual['pair_heat'].shape == (1, 0)
    np.testing.assert_array_equal(actual['boundary_pos'][0, 0], [1, 2, 3])


def test_two_steps(launch):
    case = scene(np.float32, 2, (0, 1), ((0, 0), (1, 1)), 7)
    case['pos'][:, 1, 0] = .375
    case['temperature'][:, 1] = 14
    case['heat_capacity'][:, 1] = 3
    first = reference(**case)
    actual = launch(case, first)
    case['pair'][::2] = [[1, 0], [0, 1]]
    case['xpos'][:, 0] = [.25, .25, .5]
    case['body_heat_capacity'][:, 1] = 6
    case['heat_capacity'][:, 0] = 1
    case['dt'] = 2
    case.update(temperature=first['temperature'], body_temperature=first['body_temperature'])
    second = reference(**case)
    case.update(temperature=actual['temperature'], body_temperature=actual['body_temperature'])
    launch(case, second)


def test_runtime_owner(launch):
    case = scene(np.float32, 2, (0, 1), ((0, 0), (1, 0)), 7)
    case['dt'] = 5
    before = launch(case)
    case['body_id'][::2, 0] = 1
    after = launch(case)
    np.testing.assert_array_equal(before['body_heat'][:, 1], 0)
    np.testing.assert_array_equal(after['body_heat'][::2, 0], 0)
    np.testing.assert_array_equal(after['body_heat'][::2, 1], before['body_heat'][::2, 0])
    assert (after['body_heat'][::2, 1] < 0).all()


def test_tail_isolated(launch):
    case = scene(np.float32, 2, (1, 0), ((0, 0), (1, 1), (1, 0)), 129)
    rows = np.arange(129, dtype=np.float32)
    case['smoothing_length'] = 1.5
    case['pos'][:, 0, 0] = rows % 4 / 4
    case['temperature'][:, 0] = rows / 32
    case['dt'] = (rows + 1) / 64
    case['fixed'][::2, 1] = True
    case['volume'][:, 0] = 2
    case['conductivity'][:, 0] = 3
    case['body_conductivity'][:, 1] = 2
    case['pair_valid'][::3, 1] = False
    case['pair'][::3, 1] = [-1, 999]
    before = launch(case)
    case['body_temperature'][-1] = [11, -3]
    after = launch(case)
    for name, value in before.items():
        np.testing.assert_array_equal(value[:-1], after[name][:-1], strict=True)
    assert before['heat'][-1, 0] != after['heat'][-1, 0]


def test_invalid_rows(launch):
    faults = [('pos', np.nan), ('volume', -1), ('temperature', np.inf), ('heat_capacity', 0),
              ('conductivity', np.nan), ('boundary_local', np.inf), ('boundary_volume', 0),
              ('xpos', np.nan), ('xquat', 0), ('body_conductivity', -1), ('body_temperature', np.nan),
              ('body_heat_capacity', np.inf), ('valid', False), ('boundary_valid', False)]
    case = scene(np.float32, 2, (0, 1), ((0, 0), (1, 1)), len(faults))
    for row, (name, value) in enumerate(faults):
        case[name][row, 0] = value
    case['body_id'][-1, 0] = -99
    actual = launch(case)
    np.testing.assert_array_equal(actual['pair_heat'][:, 0], 0)
    assert (actual['pair_heat'][:, 1] > 0).all()


@pytest.mark.simulator
def test_nki_array_port():
    from neuron_sim.coupling.sph_rigid.sph_rigid_heat import kernel as sph_rigid_heat

    case = scene(np.float32, count=257)
    case['temperature'][:, 0] = np.arange(257) / 64
    _compare(sph_rigid_heat.run(**case, G=2), reference(**case), case)
    case['pair'][-1] = [-1, 0]
    with pytest.raises(ValueError, match='pair'):
        sph_rigid_heat.run(**case)
