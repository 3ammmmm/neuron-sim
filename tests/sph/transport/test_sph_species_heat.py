"""Closed two-body solutions and explicit three-body mass and heat ledgers.

The kernel cases check the fused device step and its compiled program against the reference.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.transport.sph_species_heat.static import BINDING, STAGES
from neuron_sim.sph.transport.sph_species_heat import reference as numpy_ref
from neuron_sim.sph.transport.sph_species_heat import reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected):
    reference = np.asarray(expected, np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    ratio = abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), (actual, reference, ratio)


def setup_pair(dtype, count=1):
    shape = count, 2
    pos = np.zeros((*shape, 3), dtype)
    pos[:, 1, 0] = 0.5
    return dict(pos=pos, mass=np.ones(shape, dtype), density=np.ones(shape, dtype),
                concentration=np.tile(np.eye(2, dtype=dtype), (count, 1, 1)), specific_heat=[2, 4],
                temperature=np.tile(np.array([8, 2], dtype), (count, 1)), conductivity=np.ones(shape, dtype),
                smoothing_length=1, diffusivity=[1, 1], dt=np.pi / 90, valid=np.ones(shape, bool),
                pair=np.tile([[[0, 1]]], (count, 1, 1)), pair_valid=np.ones((count, 1), bool),
                fixed=np.zeros(shape, bool), commit=np.ones(count, bool))


def advance(data):
    result = numpy_ref.sph_species_heat(**data)
    assert tuple(result) == BINDING.writes
    for name, value in result.items():
        assert value.dtype == (bool if name in ('thermal_valid', 'committed') else data['pos'].dtype)
    for name in ('pair_exchange', 'pair_carried_heat', 'pair_heat'):
        np.testing.assert_array_equal(result[name][:, :, 0], -result[name][:, :, 1])
    return result


def balance(result, inventory, enthalpy):
    check(result['inventory'].sum(axis=1), np.asarray(inventory, np.float64))
    check((result['enthalpy'] + result['fixed_heat']).sum(axis=1), enthalpy)
    assert np.all(result['inventory'] >= 0)
    assert np.all(result['concentration'] <= 1)


def test_contract():
    assert numpy_ref.BINDING is BINDING and BINDING.segment == 'sph_species_heat' and STAGES == ()
    assert tuple(inspect.signature(numpy_ref.sph_species_heat).parameters) == BINDING.reads
    assert {'fixed_heat', 'committed', 'thermal_valid', 'inventory', 'temperature'} <= set(BINDING.writes)


@pytest.mark.parametrize('equal_temperature,conduct', [(True, True), (False, False), (False, True)])
def test_counterflow(dtype, equal_temperature, conduct):
    data = setup_pair(dtype)
    cold = 8 if equal_temperature else 2
    data['temperature'][0, 1] = cold
    if not conduct:
        data['conductivity'][0, 0] = 0
    result = advance(data)
    carried = cold - 4
    after = np.array([16 + carried, 4 * cold - carried])
    capacity = np.array([2.5, 3.5])
    conducted = (after[1] / 3.5 - after[0] / 2.5) / 4 if conduct else 0
    final = after + [conducted, -conducted]
    check(result['pair_exchange'], [[[[-.25, .25], [.25, -.25]]]])
    check(result['inventory'], [[[.75, .25], [.25, .75]]])
    check(result['heat_capacity'], capacity)
    check(result['pair_carried_heat'], [carried, -carried])
    check(result['pair_heat'], [conducted, -conducted])
    check(result['enthalpy'], final)
    check(result['temperature'], final / capacity)
    if equal_temperature:
        np.testing.assert_array_equal(result['temperature'], data['temperature'])
    balance(result, [1, 1], 16 + 4 * cold)


def test_same_material(dtype):
    data = setup_pair(dtype)
    data['concentration'][:] = [1, 0]
    data['mass'][0, 1] = 2
    data['density'][0, 1] = 4
    data['conductivity'][:] = [1, 3]
    result = advance(data)
    np.testing.assert_array_equal(result['carried_heat'], 0)
    np.testing.assert_array_equal(result['exchange'], 0)
    check(result['heat'], [-1.125, 1.125])
    check(result['temperature'], [8 - 1.125 / 2, 2 + 1.125 / 4])
    balance(result, [3, 0], 24)


@pytest.mark.parametrize('fixed', [(True, False), (False, True), (True, True)])
def test_reservoir(dtype, fixed):
    data = setup_pair(dtype)
    data['fixed'][:] = fixed
    result = advance(data)
    hot = 8 if fixed[0] else 14 / 2.5
    cold = 2 if fixed[1] else 10 / 3.5
    received = (hot - cold) / 4
    check(result['heat'], [-received, received])
    check(result['fixed_heat'], [-6 - received if fixed[0] else 0, 3 + received if fixed[1] else 0])
    np.testing.assert_array_equal(result['temperature'][data['fixed']], data['temperature'][data['fixed']])
    balance(result, [1, 1], 24)


@pytest.mark.parametrize('reverse', [False, True])
def test_competing_sources(dtype, reverse):
    data = setup_pair(dtype)
    data.update(pos=np.array([[[0, 0, 0], [.5, 0, 0], [-.5, 0, 0]]], dtype),
                concentration=[[[1, 0], [0, 1], [0, .5]]], temperature=[[8, 2, 4]],
                mass=[[1, 1, 1]], density=[[1, 1, 1]], conductivity=[[1, 1, 1]],
                diffusivity=[3, 1], valid=[[True] * 3], fixed=[[False] * 3],
                pair=[[[2, 0], [1, 0]]] if reverse else [[[0, 1], [0, 2]]], pair_valid=[[True, True]])
    result = advance(data)
    check(result['inventory'], [[0, .375], [.5, .75], [.5, .375]])
    check(result['exchange'], [[-1, .375], [.5, -.25], [.5, -.125]])
    check(result['carried_heat'], [-12, 6, 6])
    check(result['heat_capacity'], [1.5, 4, 2.5])
    first = (3.5 - 8 / 3) / 4
    second = (5.6 - 8 / 3) / 4
    conduction = np.array([first + second, -first, -second])
    check(result['heat'], conduction)
    check(result['temperature'], ([4, 14, 14] + conduction) / [1.5, 4, 2.5])
    check(result['pair_heat'][0, :, 0], [-second, -first] if reverse else [first, second])
    balance(result, [1, 1.5], 32)


@pytest.mark.parametrize('diffusion', [0, 4 - 2**-10, 8])
def test_empty_and_depletion(dtype, diffusion):
    data = setup_pair(dtype)
    data['concentration'][0, 1] = 0
    data['temperature'][0, 1] = 2**60
    data['diffusivity'] = diffusion
    result = advance(data)
    sent = min(diffusion / 4, 1)
    check(result['inventory'], [[1 - sent, 0], [sent, 0]])
    check(result['carried_heat'], [-16 * sent, 16 * sent])
    check(result['temperature'], [8, 8 if sent else 2**60])
    np.testing.assert_array_equal(result['thermal_valid'], [[sent < 1, sent > 0]])
    np.testing.assert_array_equal(result['heat'], 0)
    balance(result, [1, 0], 16)


def test_reversing_step(dtype):
    data = setup_pair(dtype)
    data.update(diffusivity=8, conductivity=[[0, 0]])
    first = advance(data)
    check(first['exchange'], [[-1, 1], [1, -1]])
    check(first['temperature'], [2, 8])
    check(first['carried_heat'], [-8, 8])
    data.update(concentration=first['concentration'], temperature=first['temperature'])
    second = advance(data)
    check(second['exchange'], [[1, -1], [-1, 1]])
    check(second['carried_heat'], [8, -8])
    check(second['temperature'], [8, 2])
    balance(second, [1, 1], 24)


def test_receiver_limit(dtype):
    data = setup_pair(dtype)
    data.update(mass=[[2, 1]], specific_heat=[2, 4, 1], diffusivity=[8, 0, 2], conductivity=[[0, 0]],
                concentration=[[[.75, .5, 0], [.5, .25, 1]]])
    result = advance(data)
    check(result['exchange'], [[-.5, 0, 1], [.5, 0, -1]])
    check(result['concentration'], [[.5, .5, .5], [1, .25, 0]])
    check(result['carried_heat'], [-6, 6])
    check(result['temperature'], [50 / 7, 4])
    balance(result, [2, 1.25, 1], 62)


def test_local_rollback(dtype):
    data = setup_pair(dtype, 3)
    data['conductivity'][1] = np.finfo(dtype).max
    data['valid'][2, 1] = False
    result = advance(data)
    np.testing.assert_array_equal(result['committed'], [True, False, True])
    np.testing.assert_array_equal(result['thermal_valid'], [[True, True], [True, True], [True, False]])
    check(result['heat_capacity'], [[2.5, 3.5], [2, 4], [2, 0]])
    check(result['carried_heat'], [[-2, 2], [0, 0], [0, 0]])
    np.testing.assert_array_equal(result['temperature'][1:], data['temperature'][1:])
    np.testing.assert_array_equal(result['concentration'][1:], data['concentration'][1:])


@pytest.mark.parametrize('mode', ['padding', 'outside', 'zero_step', 'invalid', 'reject', 'overflow'])
def test_atomic_noop(dtype, mode):
    data = setup_pair(dtype)
    if mode == 'padding':
        data.update(pair=[[[-12, 999]]], pair_valid=[[False]])
    elif mode == 'outside':
        data['pos'][0, 1, 0] = 1
    elif mode == 'zero_step':
        data['dt'] = 0
    elif mode == 'invalid':
        data['temperature'][0, 1] = np.nan
    elif mode == 'reject':
        data['commit'] = False
    else:
        data['conductivity'][:] = np.finfo(dtype).max
    result = advance(data)
    np.testing.assert_array_equal(result['committed'], [mode not in ('reject', 'overflow')])
    np.testing.assert_array_equal(result['thermal_valid'], [[True, mode != 'invalid']])
    for name in ('temperature', 'concentration'):
        np.testing.assert_array_equal(result[name].view(np.uint8), data[name].view(np.uint8))
    for name in ('exchange', 'pair_exchange', 'carried_heat', 'pair_carried_heat', 'heat', 'pair_heat', 'fixed_heat'):
        np.testing.assert_array_equal(result[name], 0)
    if mode != 'invalid':
        check(result['heat_capacity'], [2, 4])
        balance(result, [1, 1], 24)


def test_mixed_batch(dtype):
    data = setup_pair(dtype, 129)
    rows = np.arange(129)
    flip = rows % 2 == 1
    data['concentration'][flip] = np.eye(2)[::-1]
    data['dt'] = (rows % 5) * (np.pi / 360)
    data['commit'] = rows % 7 != 3
    data['pair_valid'][:, 0] = rows % 11 != 5
    original = {name: np.copy(value) for name, value in data.items()}
    result = advance(data)
    for name in data:
        np.testing.assert_array_equal(data[name], original[name])
    np.testing.assert_array_equal(result['committed'], data['commit'])
    amount = (rows % 5) / 16 * data['commit'] * data['pair_valid'][:, 0]
    left = np.where(flip, 4, 2)
    right = 6 - left
    capacity = left + amount * (right - left)
    carried = amount * (2 * right - 8 * left)
    hot = 8 * left + carried
    cold = 2 * right - carried
    heat = amount * (cold / (6 - capacity) - hot / capacity)
    check(result['exchange'][:, 0, 0], np.where(flip, amount, -amount))
    check(result['carried_heat'][:, 0], carried)
    check(result['heat'][:, 0], heat)
    check(result['temperature'][:, 0], (hot + heat) / capacity)
    check(result['temperature'][:, 1], (cold - heat) / (6 - capacity))
    balance(result, [1, 1], 8 * left + 2 * right)


@pytest.mark.parametrize('key,value', [('specific_heat', [1, 0]), ('specific_heat', [2]),
                                       ('pair', [[[0, 0]]]), ('dt', -1), ('diffusivity', -1)])
def test_invalid_input(key, value):
    data = setup_pair(np.float64)
    data[key] = value
    with pytest.raises(ValueError):
        numpy_ref.sph_species_heat(**data)


def _case(kind, nenv):
    data = setup_pair(np.float32, nenv)
    if kind in ('shared', 'permuted', 'duplicate'):
        data.update(pos=np.zeros((nenv, 3, 3), np.float32), mass=np.ones((nenv, 3), np.float32),
                    density=np.ones((nenv, 3), np.float32), conductivity=np.ones((nenv, 3), np.float32),
                    valid=np.ones((nenv, 3), bool), fixed=np.zeros((nenv, 3), bool),
                    temperature=np.tile(np.array([8, 2, 4], np.float32), (nenv, 1)), diffusivity=[3, 1],
                    concentration=np.tile(np.array([[1, 0], [0, 1], [0, .5]], np.float32), (nenv, 1, 1)),
                    pair=np.tile([[0, 1], [0, 2]], (nenv, 1, 1)), pair_valid=np.ones((nenv, 2), bool))
        data['pos'][:, :, 0] = [0, .5, -.5]
        if kind == 'permuted':
            data['pair'] = data['pair'][:, ::-1, ::-1]
        if kind == 'duplicate':
            data['pair'][:, 1] = [1, 0]
    elif kind == 'receiver':
        data.update(mass=[[2, 1]], specific_heat=[2, 4, 1], diffusivity=[8, 0, 2], conductivity=[[0, 0]],
                    concentration=np.array([[[.75, .5, 0], [.5, .25, 1]]], np.float32))
    elif kind == 'fixed':
        data['fixed'][:] = [[True, False], [False, True], [True, True]]
    elif kind == 'rollback':
        data['conductivity'][1] = np.finfo(np.float32).max
        data['valid'][2, 1] = False
        data['commit'][3] = False
    elif kind == 'invalid':
        data['temperature'][0, 0] = np.nan
        data['concentration'][1, 0, 1] = 1.1
        data['concentration'][2, 1, 1] = np.nan
        data['pos'][3, 1, 0] = np.inf
        data['mass'][4, 0] = -1
        data['density'][5, 0] = 0
        data['conductivity'][6, 1] = -1
    elif kind == 'depletion':
        data['concentration'] = data['concentration'][:, :, :1]
        data['specific_heat'] = [2]
        data['temperature'][:, 1] = 2**60
        data['diffusivity'] = 1
        data['dt'] = np.array([0, 4 - 2**-10, 8], np.float32) * np.float32(np.pi / 90)
    elif kind == 'reverse':
        data['diffusivity'] = 8
        data['conductivity'][:] = 0
    elif kind == 'same':
        data['concentration'][:] = [1, 0]
        data['mass'][:, 1] = 2
        data['density'][:, 1] = 4
        data['conductivity'][:, 1] = 3
    elif kind == 'padding':
        data['pair_valid'][:] = False
        data['pair'][:] = [-12, 999]
    elif kind == 'outside':
        data['pos'][:, 1, 0] = [1, 1.5, 2]
    elif kind == 'isothermal':
        data['temperature'][:] = 8
    elif kind == 'insulated':
        data['conductivity'][:, 0] = 0
    elif kind == 'tail':
        rows = np.arange(nenv)
        data['concentration'][1::2] = np.eye(2)[::-1]
        data['pair'][::3] = [1, 0]
        data['dt'] = (rows % 5).astype(np.float32) * np.float32(np.pi / 360)
        data['commit'] = rows % 7 != 3
        data['pair_valid'][:, 0] = rows % 11 != 5
        data['fixed'][-1, 1] = True
    elif kind == 'dynamic':
        rng = np.random.default_rng(173)
        for name in ('mass', 'density', 'conductivity'):
            data[name][:] = rng.uniform(.8, 1.4, data[name].shape)
        data['pos'][:] = rng.uniform(-.3, .3, data['pos'].shape)
        data['concentration'][:] = rng.uniform(.2, .8, data['concentration'].shape)
        data['temperature'][:] = rng.uniform(1, 6, data['temperature'].shape)
        data['dt'] = np.linspace(.001, .01, nenv, dtype=np.float32)
    else:
        assert kind in ('counterflow', 'material')
    return data


def _compiled(data, expected, folder, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_species_heat import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.fresh()
    packed = device._pack(**data)
    nenv, count, channels = packed.concentration.shape
    kernel = device.build(count, packed.pair.shape[1], channels)
    assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    chunks = []
    for batch, args in enumerate(kernel.batches(packed)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(path),
                                                 simulate_compiled=True)
        report = resources(path)
        assert Path(neff).stat().st_size and 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['DMA'] == kernel.instructions['DMA']
        chunks.append(outputs)
    result = {}
    for name, arrays in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        value = np.concatenate(arrays).reshape(-1, *expected[name].shape[1:])[:nenv]
        if name in ('thermal_valid', 'committed'):
            assert value.dtype == np.int32 and np.all((value == 0) | (value == 1))
            value = value.astype(bool)
        result[name] = value
    return result


def _compare(actual, expected, data):
    assert tuple(actual) == BINDING.writes
    for name, target in expected.items():
        value = actual[name]
        assert value.dtype == target.dtype and value.shape == target.shape, name
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite], err_msg=name)
        baseline = target[finite].astype(np.float64)
        error = abs(value[finite].astype(np.float64) - baseline)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(baseline)))
        peak = ratio.max(initial=0.)
        assert peak <= 1, (name, peak, value, target)
    for name in ('temperature', 'concentration'):
        initial = np.asarray(data[name], np.float32)
        unchanged = expected[name].view(np.uint32) == initial.view(np.uint32)
        assert actual[name][unchanged].tobytes() == initial[unchanged].tobytes(), name
    for name in ('pair_exchange', 'pair_heat', 'pair_carried_heat'):
        np.testing.assert_array_equal(actual[name][:, :, 0], -actual[name][:, :, 1])
        disabled = ~data['pair_valid']
        assert actual[name][disabled].tobytes() == expected[name][disabled].tobytes()
    for name in BINDING.writes[5:12]:
        rejected = ~expected['committed']
        assert actual[name][rejected].tobytes() == expected[name][rejected].tobytes()
    old_capacity = (np.asarray(data['concentration'], np.float64) * data['specific_heat']).sum(axis=2) * data['mass']
    old_energy = old_capacity * data['temperature']
    participating = expected['thermal_valid'] | (expected['carried_heat'] != 0)
    balance = actual['enthalpy'].astype(np.float64) - old_energy + actual['fixed_heat']
    balance -= actual['carried_heat'].astype(np.float64) + actual['heat']
    scale = abs(old_energy) + 1
    for name in ('enthalpy', 'fixed_heat', 'carried_heat', 'heat'):
        scale += abs(expected[name].astype(np.float64))
    assert np.all(abs(balance[participating]) <= 16 * np.finfo(np.float32).eps * scale[participating])


@pytest.mark.parametrize('kind,nenv', [('counterflow', 1), ('same', 1), ('fixed', 3), ('isothermal', 1),
                                      ('insulated', 1), ('shared', 3), ('permuted', 1), ('duplicate', 1),
                                      ('depletion', 3), ('receiver', 1), ('reverse', 1), ('material', 3),
                                      ('rollback', 4), ('invalid', 7), ('padding', 1), ('outside', 3),
                                      ('dynamic', 17), ('tail', 129)])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_step(level, kind, nenv, tmp_path, monkeypatch):
    from neuron_sim.sph.transport.sph_species_heat import kernel as device

    assert device.BINDING is BINDING
    data = _case(kind, nenv)
    control = {name: np.copy(value) for name, value in data.items()}
    for frame in range(2 if kind in ('reverse', 'material') else 1):
        if frame and kind == 'material':
            for state in (control, data):
                state.update(specific_heat=[5, 1], diffusivity=[.3, .7], smoothing_length=1.25)
                state['conductivity'][:] = [.5, 2]
                state['pair'][1] = [1, 0]
        expected = reference.sph_species_heat(**control)
        with monkeypatch.context() as patch:
            patch.setattr(reference, 'sph_species_heat',
                          lambda *args, **kwargs: pytest.fail('device called the NumPy reference'))
            if level == 'nki':
                actual = device.sph_species_heat(**data)
            else:
                actual = _compiled(data, expected, tmp_path / str(frame), patch)
        _compare(actual, expected, control)
        if kind == 'reverse':
            assert actual['carried_heat'][0, 0] * (-1 if frame == 0 else 1) > 0
        for name in ('temperature', 'concentration'):
            data[name], control[name] = actual[name], expected[name]


@pytest.mark.simulator
def test_nki_detect_swapped_heat_ownership(monkeypatch):
    from neuron_sim.sph.transport.sph_species_heat import kernel as device

    data = _case('shared', 1)
    expected = reference.sph_species_heat(**data)
    mix = device._mix

    def swapped(cx, *args):
        pair, carried, fixed, mixed = mix(cx, *args)
        return cx.binary('neg', pair), cx.binary('neg', carried), fixed, mixed

    monkeypatch.setattr(device, '_mix', swapped)
    with pytest.raises(AssertionError, match='pair_carried_heat'):
        _compare(device.sph_species_heat(**data), expected, data)


@pytest.mark.simulator
def test_nki_no_slots():
    from neuron_sim.sph.transport.sph_species_heat import kernel as device

    data = _case('counterflow', 3)
    data.update(pair=data['pair'][:, :0], pair_valid=data['pair_valid'][:, :0])
    _compare(device.sph_species_heat(**data, G=2), reference.sph_species_heat(**data), data)
