"""Run the same asynchronous frames through both NKI execution levels."""

import inspect
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_thermal_clock import static as ports
from neuron_sim.fem.thermal.fem_thermal_clock import reference as clock
from neuron_sim.fem.thermal.fem_thermal_clock.static import BINDING, STATE
from neuron_sim.fem.thermal.fem_thermal_clock.reference import fem_thermal_clock as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def inputs(dtype, size=1):
    index = np.arange(size)
    reference = np.vstack((np.zeros(3), np.eye(3))).astype(dtype)
    position = np.repeat(reference[None], size, axis=0)
    position[:, 1, 0] += index % 5 / 4
    position[:, 2, 1] += index % 3 / 8
    velocity = np.zeros_like(position)
    velocity[:, 1, 0] = 0.5
    velocity[:, 2, 1] = -0.125
    temperature = np.tile(np.array([1, 3, 2, 4], dtype), (size, 1))
    temperature[:, 0] += index % 7 / 8
    zeros = np.zeros(size, dtype)
    return dict(
        reference=reference, tets=np.array([[0, 1, 2, 3]]), faces=np.array([[0, 1, 2], [3, 1, 0]]),
        lame_lambda=np.zeros(1, dtype), lame_mu=np.zeros(1, dtype), bulk=np.zeros(1, dtype),
        shear=np.zeros(1, dtype), density=np.ones(1, dtype), position=position, velocity=velocity,
        temperature=temperature, time=zeros.copy(), pending_heat=np.zeros_like(temperature),
        pending_dt=zeros.copy(), next_thermal_time=zeros + 0.25, remaining_dt=zeros.copy(),
        dt=zeros + 0.625, mechanical_dt=zeros + 0.125, thermal_period=zeros + 0.25,
        max_substeps=np.full(size, 10, np.int32), acceleration=np.zeros_like(position),
        fixed=np.zeros_like(temperature, bool), capacity=np.tile(np.array([2, 3, 4, 5], dtype), (size, 1)),
        ambient=np.tile(np.array([8, -2], dtype), (size, 1)), coefficient=np.tile(np.array([2, 1], dtype), (size, 1)),
        thermal_fixed=np.zeros_like(temperature, bool), insulated=np.zeros((size, 2), bool),
    )


def timetable(data, row):
    """Merge two integer tick grids; integrate linear triangles at edge midpoints."""
    def ticks(name):
        return int(data[name][row] * 64)

    start = ticks('time')
    request = ticks('remaining_dt') + ticks('dt')
    stride = ticks('mechanical_dt')
    end = start + min(request, stride * int(data['max_substeps'][row]))
    mechanical = list(range(start + stride, end, stride)) + ([end] if end > start else [])
    first, period = ticks('next_thermal_time'), ticks('thermal_period')
    thermal = list(range(first, end + 1, period))
    position, velocity, temperature, heat = (
        data[name][row].astype(np.float64) for name in ('position', 'velocity', 'temperature', 'pending_heat')
    )
    fixed = data['thermal_fixed'][row]
    committed = np.zeros_like(heat)
    previous = start
    for event in sorted(set(mechanical + thermal)):
        for face, nodes in enumerate(data['faces']):
            if data['insulated'][row, face]:
                continue
            origin, second, third = position[nodes]
            edges = np.stack((second - origin, third - origin))
            area = np.sqrt(np.linalg.det(edges @ edges.T)) / 2
            weight = area * data['coefficient'][row, face] * (event - previous) / 64 / 6
            for left, right in zip(nodes, np.roll(nodes, 1), strict=True):
                midpoint = (temperature[left] + temperature[right]) / 2
                heat[[left, right]] += weight * (data['ambient'][row, face] - midpoint)
        if event in mechanical:
            position = data['position'][row] + velocity * ((event - start) / 64)
        if event in thermal:
            temperature[~fixed] += heat[~fixed] / data['capacity'][row, ~fixed]
            committed += heat
            heat.fill(0)
        previous = event
    last = thermal[-1] if thermal else start - ticks('pending_dt')
    return dict(
        position=position, velocity=velocity, temperature=temperature, time=end / 64, pending_heat=heat,
        pending_dt=(end - last) / 64, next_thermal_time=(first + len(thermal) * period) / 64,
        remaining_dt=(request - end + start) / 64, advanced_dt=(end - start) / 64,
        substeps=len(mechanical), updates=len(thermal), last_thermal_time=last / 64 if thermal else 0,
        committed_heat=committed, support_heat=np.where(fixed, committed, 0),
    )


def check(data):
    expected = [timetable(data, row) for row in range(len(data['time']))]
    original = {name: value.copy() for name, value in data.items()}
    result = clock.fem_thermal_clock(**data)
    for name, value in data.items():
        assert value.tobytes() == original[name].tobytes()
    dtype = data['position'].dtype
    for name, actual in result._asdict().items():
        target = np.array([record[name] for record in expected])
        assert actual.shape == target.shape
        assert actual.dtype == (np.int32 if name in ('substeps', 'updates') else dtype)
        if name in ('temperature', 'pending_heat', 'committed_heat', 'support_heat'):
            ratio = np.abs(actual - target) / (16 * np.finfo(dtype).eps * (np.abs(target) + 1))
            assert np.all(ratio <= 1), (name, ratio.max())
        else:
            np.testing.assert_array_equal(actual, target)
    unchanged = data['thermal_fixed'] | (result.updates[:, None] == 0)
    assert result.temperature[unchanged].tobytes() == data['temperature'][unchanged].tobytes()
    return result


def test_binding():
    assert clock.BINDING is ports.BINDING
    assert ports.BINDING.segment == 'fem_thermal_clock'
    args = inspect.getfullargspec(clock.fem_thermal_clock).args
    assert tuple(args) == ports.BINDING.reads
    assert ports.BINDING.writes == clock.FemThermalClock._fields
    assert ports.STATE == tuple(args[:8]) == ports.BINDING.writes[:8]


@pytest.mark.parametrize(('step', 'period', 'duration', 'budget'), [
    (8, 16, 40, 5), (12, 7, 38, 4), (32, 4, 32, 1), (8, 8, 24, 3),
    (8, 12, 0, 5), (8, 12, 32, 0), (8, 12, 36, 2), (12, 24, 17, 2), (12, 8, 16, 2),
])
def test_event_table(dtype, step, period, duration, budget):
    data = inputs(dtype)
    data['mechanical_dt'][:] = step / 64
    data['thermal_period'][:] = data['next_thermal_time'][:] = period / 64
    data['dt'][:] = duration / 64
    data['max_substeps'][:] = budget
    check(data)


def test_partial_inventory_and_tie(dtype):
    data = inputs(dtype)
    data['temperature'].fill(0)
    data['capacity'].fill(1)
    data['ambient'].fill(6)
    data['insulated'][:, 1] = True
    data['dt'][:] = 0.125
    first = check(data)
    np.testing.assert_array_equal(first.pending_heat, [[0.25, 0.25, 0.25, 0]])
    data.update(zip(ports.STATE, first[:8], strict=True))
    second = check(data)
    total = 0.25 * (1 + (1 + 1 / 16) * (1 - 1 / 64))
    np.testing.assert_array_equal(second.temperature, [[total, total, total, 0]])
    np.testing.assert_array_equal(second.pending_heat, 0)
    data.update(zip(ports.STATE, second[:8], strict=True))
    check(data)


def test_reference_checkpoint(dtype):
    data = inputs(dtype)
    data['thermal_period'][:] = data['next_thermal_time'][:] = 3 / 16
    full = check(data)
    data['max_substeps'][:] = 2
    partial = check(data)
    assert partial.pending_dt[0] == 1 / 16 and partial.remaining_dt[0] == 3 / 8
    data.update({name: getattr(partial, name).copy() for name in ports.STATE})
    data['dt'][:] = 0
    data['max_substeps'][:] = 3
    resumed = check(data)
    for name in ports.STATE:
        np.testing.assert_array_equal(getattr(resumed, name), getattr(full, name))


@pytest.mark.parametrize('size', [7, 129])
def test_reference_async_batch(dtype, size):
    data = inputs(dtype, size)
    index = np.arange(size)
    data['time'][:] = (index % 8 + 4) / 64
    data['pending_dt'][:] = (index % 4) / 64
    data['pending_heat'][:] = data['pending_dt'][:, None] * np.array([1, -2, 0, 3], dtype)
    data['thermal_period'][:] = (5 + index % 9) / 64
    data['next_thermal_time'][:] = data['time'] + data['thermal_period'] - data['pending_dt']
    data['mechanical_dt'][:] = (3 + index % 13) / 64
    data['max_substeps'][:] = index % 7
    data['dt'][:] = (index % 43) / 64
    data['thermal_fixed'][::3, 1] = True
    data['capacity'][::3, 1] = 0
    data['insulated'][::5, 0] = True
    data['insulated'][::7, 1] = True
    first = check(data)
    data.update(zip(ports.STATE, first[:8], strict=True))
    data['max_substeps'][:] = 16
    data['dt'][:] = 5 / 64
    check(data)


def test_short_frame_at_large_time(dtype):
    data = inputs(dtype)
    data['time'][:] = 1024
    data['next_thermal_time'][:] = 1025
    data['dt'][:] = 0.01
    data['temperature'].fill(0)
    data['ambient'].fill(6)
    data['insulated'][:, 1] = True
    result = clock.fem_thermal_clock(**data)
    np.testing.assert_array_equal(result.pending_dt, data['dt'])
    np.testing.assert_array_equal(result.pending_heat, np.array([[0.02, 0.02, 0.02, 0]], dtype))


def test_individual_deadlines(dtype):
    data = inputs(dtype)
    data['velocity'].fill(0)
    data['temperature'].fill(0)
    data['ambient'].fill(6)
    data['capacity'].fill(1)
    data['insulated'][:, 1] = True
    data['mechanical_dt'][:] = 1
    data['thermal_period'][:] = data['next_thermal_time'][:] = 0.125
    for count in range(1, 9):
        data['dt'][:] = count / 8
        result = check(data)
        assert result.last_thermal_time[0] == count / 8
        assert result.updates[0] == count
        assert result.substeps[0] == 1


def test_unrepresentable_clocks(dtype):
    data = inputs(dtype)
    data['time'][:] = 1
    data['next_thermal_time'][:] = 1.125
    data['mechanical_dt'][:] = np.finfo(dtype).tiny
    with pytest.raises(FloatingPointError, match='mechanical'):
        clock.fem_thermal_clock(**data)
    data['mechanical_dt'][:] = 0.125
    data['thermal_period'][:] = np.finfo(dtype).tiny
    with pytest.raises(FloatingPointError, match='thermal'):
        clock.fem_thermal_clock(**data)


def test_mechanics_not_split_by_heat(dtype):
    data = inputs(dtype)
    data['velocity'].fill(0)
    data['acceleration'][:, :, 2] = 2
    data['fixed'][:, 0] = True
    data['dt'][:] = data['mechanical_dt'][:] = 0.5
    data['thermal_period'][:] = data['next_thermal_time'][:] = 0.125
    result = clock.fem_thermal_clock(**data)
    np.testing.assert_array_equal(result.substeps, [1])
    np.testing.assert_array_equal(result.updates, [4])
    np.testing.assert_array_equal(result.velocity[0, :, 2], [0, 1, 1, 1])
    np.testing.assert_array_equal(result.position[0, :, 2], [0, 0.5, 0.5, 1.5])


@pytest.mark.parametrize(('field', 'value'), [
    ('mechanical_dt', 0), ('thermal_period', -1), ('dt', np.nan), ('max_substeps', -1),
    ('next_thermal_time', 0), ('pending_dt', -1), ('remaining_dt', -1), ('capacity', 0),
])
def test_invalid_state(dtype, field, value):
    data = inputs(dtype)
    data[field].fill(value)
    with pytest.raises(ValueError):
        clock.fem_thermal_clock(**data)


def _model(data):
    return {name: data.pop(name) for name in tuple(data) if name not in BINDING.reads}


def _report(folder):
    from neuron_sim.runtime.conv import CAPACITY

    path, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(path.read_text())['functions']
    counts = Counter(op['engine'] for block in function['blocks'] for op in block['instructions'])
    occupied = set()
    for allocation in function['allocations']:
        if allocation.get('Skind') == 'register':
            continue
        for location in allocation['memorylocations']:
            if location['type'] == 'SB' and not location.get('runtime_reserved'):
                assert location['allocated'] and location['dims'][0] == 128
                occupied.update(range(location['addr'], location['addr'] + location['dims'][1]))
    assert 0 < len(occupied) <= CAPACITY and counts['DVE'] and counts['DMA']
    return len(occupied), dict(counts)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, monkeypatch, tmp_path):
    from nki import _config
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    folders = iter(range(100))

    def run(kernel, data):
        assert 0 < kernel.sbuf_peak <= CAPACITY
        assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
        if request.param == 'nki':
            with simulator_only():
                return kernel.run(**data)
        compile_trn2 = compiled.namespace()['compile_trn2']

        def launch(*args):
            folder = tmp_path / str(next(folders))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            _report(folder)
            return outputs

        return kernel.run(**data, launch=launch)

    return run


def _check(actual, expected, data):
    assert actual._fields == expected._fields == BINDING.writes
    idle = expected.substeps == 0
    worst = (0., '', ())
    for name, value, target in zip(BINDING.writes, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        assert np.isfinite(value).all() and np.isfinite(target).all()
        if name in STATE:
            assert value[idle].tobytes() == target[idle].tobytes(), name
        if target.ndim == 1:
            np.testing.assert_array_equal(value, target, err_msg=name)
        else:
            reference = target.astype(np.float64)
            ratio = abs(value - reference) / (16 * np.finfo(np.float32).eps * (abs(reference) + 1))
            index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
            worst = max(worst, (float(ratio.max()), name, index))
            assert ratio.max() <= 1, (name, index, ratio.max())
    for name in ('position', 'velocity', 'temperature'):
        fixed = data['thermal_fixed' if name == 'temperature' else 'fixed']
        assert getattr(actual, name)[fixed].tobytes() == data[name][fixed].tobytes()
    tied = (actual.last_thermal_time == actual.time) & (actual.updates > 0)
    assert not actual.pending_heat[tied].any() and not actual.pending_dt[tied].any()
    assert not actual.support_heat[~data['thermal_fixed']].any()
    assert not actual.committed_heat[actual.updates == 0].any()


def _frames(execute, data, change=None, events=12):
    from neuron_sim.fem.thermal.fem_thermal_clock import kernel as clock

    model = _model(data)
    kernel = clock.build(**model, event_capacity=events)
    control = {key: value.copy() for key, value in data.items()}
    expected = numpy_ref(**control, **model)
    actual = execute(kernel, data)
    _check(actual, expected, data)
    if change:
        for fields, result in ((control, expected), (data, actual)):
            fields.update(zip(STATE, result[:8], strict=True))
            change(fields)
        second = execute(kernel, data)
        _check(second, numpy_ref(**control, **model), data)
        return actual, second
    return actual


@pytest.mark.parametrize('stride,first,period,duration,budget', [
    (8, 16, 16, 40, 5), (12, 7, 7, 38, 4), (32, 4, 4, 32, 1), (8, 8, 8, 24, 3),
    (8, 12, 12, 0, 5), (8, 12, 12, 32, 0), (8, 12, 12, 38, 2), (8, 19, 8, 14, 2),
    (18, 3, 5, 29, 3), (21, 20, 3, 22, 4),
])
def test_schedule(execute, stride, first, period, duration, budget):
    data = inputs(np.float32)
    data['mechanical_dt'][:] = stride / 64
    data['thermal_period'][:] = period / 64
    data['next_thermal_time'][:] = first / 64
    data['dt'][:] = duration / 64
    data['max_substeps'][:] = budget
    data['pending_heat'][:] = [0.25, -0.5, 0.125, 1.25]
    data['pending_dt'][:] = 1 / 64
    actual = _frames(execute, data)
    advanced = min(duration, stride * budget)
    assert actual.advanced_dt[0] == advanced / 64
    assert actual.updates[0] == len(range(first, advanced + 1, period))


def test_kernel_checkpoint(execute):
    data = inputs(np.float32, 7)
    data['thermal_period'][:] = data['next_thermal_time'][:] = 3 / 16
    full = numpy_ref(**data)
    data['max_substeps'][:] = 2

    def resume(fields):
        fields['dt'].fill(0)
        fields['max_substeps'].fill(3)

    partial, resumed = _frames(execute, data, resume)
    assert (partial.remaining_dt == 3 / 8).all() and (partial.pending_dt == 1 / 16).all()
    for name in STATE:
        np.testing.assert_allclose(getattr(resumed, name), getattr(full, name), rtol=0, atol=16 * np.finfo('f').eps)


def test_period_switch(execute):
    data = inputs(np.float32, 7)
    data['dt'][:] = 1 / 8
    data['thermal_fixed'][:, 0] = True
    data['capacity'][:, 0] = 0

    def switch(fields):
        fields['dt'].fill(3 / 8)
        fields['thermal_period'][:] = np.arange(2, 9) / 64
        fields['ambient'][:, 0] *= -1

    partial, resumed = _frames(execute, data, switch, 16)
    assert partial.pending_heat.any() and not partial.updates.any()
    np.testing.assert_array_equal(resumed.updates, 1 + 16 // np.arange(2, 9))
    assert resumed.support_heat[:, 0].any()


def _mixed(count):
    data = inputs(np.float32, count)
    index = np.arange(count)
    data['time'][:] = (index % 8 + 4) / 64
    data['pending_dt'][:] = (index % 4) / 64
    data['pending_heat'][:] = data['pending_dt'][:, None] * np.array([1, -2, 0, 3], np.float32)
    data['thermal_period'][:] = (5 + index % 9) / 64
    data['next_thermal_time'][:] = data['time'] + data['thermal_period'] - data['pending_dt']
    data['mechanical_dt'][:] = (3 + index % 13) / 64
    data['max_substeps'][:] = index % 7
    data['dt'][:] = (index % 43) / 64
    data['thermal_fixed'][::3, 1] = True
    data['capacity'][::3, 1] = 0
    data['insulated'][::5, 0] = True
    data['insulated'][::7, 1] = True
    data['velocity'][::2, 0, 0] = -0.
    return data


def test_kernel_async_batch(execute):
    def drain(fields):
        fields['dt'].fill(5 / 64)
        fields['max_substeps'].fill(16)

    first, second = _frames(execute, _mixed(129), drain, 26)
    assert (first.substeps == 0).any() and (first.remaining_dt > 0).any() and first.updates[-1] > 0
    assert not second.remaining_dt.any()


def test_accelerated_tie(execute):
    data = inputs(np.float32)
    data['velocity'].fill(0)
    data['acceleration'][:, :, 2] = 2
    data['fixed'][:, 0] = True
    data['dt'][:] = data['mechanical_dt'][:] = 0.5
    data['thermal_period'][:] = data['next_thermal_time'][:] = 0.125
    actual = _frames(execute, data)
    exact = np.array([0, 0.5, 0.5, 1.5])
    assert (abs(actual.position[0, :, 2] - exact) <= 16 * np.finfo(np.float32).eps * (abs(exact) + 1)).all()
    assert actual.substeps[0] == 1 and actual.updates[0] == 4


def test_elastic_damping(execute):
    data = inputs(np.float32, 7)
    for name, value in zip(('lame_lambda', 'lame_mu', 'bulk', 'shear'), (1., 0.5, 0.04, 0.02), strict=True):
        data[name].fill(value)
    data['fixed'][::2, 0] = True
    data['acceleration'][:, 2, 0] = 0.5
    data['dt'][:] = 0.043
    data['mechanical_dt'][:] = 0.015
    data['thermal_period'][:] = data['next_thermal_time'][:] = 0.01
    actual = _frames(execute, data, events=8)
    assert (actual.velocity[:, 1, 0] != 0.5).any()


def test_absolute_deadline(execute):
    data = inputs(np.float32, 7)
    data['time'][:] = 1024
    data['dt'][:] = 0.01
    end = data['time'] + data['dt']
    data['next_thermal_time'][:] = end
    data['next_thermal_time'][1::2] = np.nextafter(end[1::2], np.float32(np.inf))
    actual = _frames(execute, data)
    np.testing.assert_array_equal(actual.updates, [1, 0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(actual.pending_dt[1::2], data['dt'][1::2])


def test_insulated_inventory(execute):
    data = inputs(np.float32, 7)
    data['insulated'].fill(True)
    data['pending_heat'][:] = [0.75, -0.25, 1.5, 2]
    data['thermal_fixed'][:, 3] = True
    actual = _frames(execute, data)
    np.testing.assert_array_equal(actual.committed_heat, data['pending_heat'])


def test_collapsed_surface(execute):
    data = inputs(np.float32, 7)
    data['position'][:, 1] = 0
    data['dt'][:] = 0.125
    actual = _frames(execute, data)
    assert not actual.pending_heat.any()


@pytest.mark.parametrize('empty', [False, True])
def test_shared_nodes(execute, empty):
    data = _mixed(7)
    data['reference'] = np.vstack((data['reference'], np.array([[0.25, 0.5, -1]], np.float32)))
    data['tets'] = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
    data['faces'] = np.array([[0, 1, 4], [3, 1, 0]])
    for name in ('lame_lambda', 'lame_mu', 'bulk', 'shear'):
        data[name] = np.array([0.02, 0.04], np.float32)
    data['density'] = np.array([1., 2.], np.float32)
    for name in ('position', 'velocity', 'acceleration', 'fixed', 'temperature', 'pending_heat', 'capacity',
                 'thermal_fixed'):
        data[name] = np.concatenate((data[name], data[name][:, 3:]), axis=1)
    data['position'][:, 4] = data['reference'][4]
    data['dt'].fill(0.1)
    data['mechanical_dt'].fill(0.04)
    if empty:
        data['faces'] = data['faces'][:0]
        for name in ('ambient', 'coefficient', 'insulated'):
            data[name] = data[name][:, :0]
    _frames(execute, data, events=8)


def test_free_nodes(execute):
    data = inputs(np.float32, 7)
    for name in ('lame_lambda', 'lame_mu', 'bulk', 'shear', 'density', 'tets', 'faces'):
        data[name] = data[name][:0]
    for name in ('ambient', 'coefficient', 'insulated'):
        data[name] = data[name][:, :0]
    data['pending_heat'][:, 2] = 1
    data['acceleration'].fill(2.)
    _frames(execute, data)


@pytest.mark.simulator
def test_nki_event_capacity():
    from neuron_sim.fem.thermal.fem_thermal_clock import kernel as clock

    data = inputs(np.float32)
    data['mechanical_dt'].fill(1.)
    data['thermal_period'].fill(1 / 16)
    with pytest.raises(OverflowError, match='event capacity'):
        clock.fem_thermal_clock(**data, event_capacity=6)
    _check(clock.fem_thermal_clock(**data, event_capacity=7), numpy_ref(**data), data)


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['mechanical_dt', 'thermal_period'])
def test_nki_stalled_clock(field):
    from neuron_sim.fem.thermal.fem_thermal_clock import kernel as clock

    data = inputs(np.float32)
    data['time'].fill(1.)
    data['next_thermal_time'].fill(1.125)
    data[field].fill(np.finfo(np.float32).tiny)
    with pytest.raises(FloatingPointError):
        clock.fem_thermal_clock(**data, event_capacity=4)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['request', 'double'])
def test_nki_reject_fault(monkeypatch, fault):
    from neuron_sim.fem.thermal.fem_thermal_clock import kernel as clock

    data = inputs(np.float32)
    data['max_substeps'][:] = 4
    expected = numpy_ref(**data)
    exchange, commit, emit = clock._exchange, clock._commit, clock.emit

    def wrong_span(cx, fields, *args):
        def use_request(ctx, faces, position, temperature, ambient, coefficient, span):
            return exchange(ctx, faces, position, temperature, ambient, coefficient, fields[BINDING.reads.index('dt')])

        monkeypatch.setattr(clock, '_exchange', use_request)
        return emit(cx, fields, *args)

    def repeat(cx, heat, *args):
        old = cx.binary('copy', heat)
        commit(cx, heat, *args)
        cx.issue('copy', heat, old)

    if fault == 'request':
        monkeypatch.setattr(clock, 'emit', wrong_span)
    else:
        monkeypatch.setattr(clock, '_commit', repeat)
    wrong = clock.fem_thermal_clock(**data, event_capacity=6)
    with pytest.raises(AssertionError, match='temperature'):
        _check(wrong, expected, data)
