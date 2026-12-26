"""Physical-batch checks against the float32 RC circuit reference.

Scalar circuit, power ledgers and analytic polarization trajectories.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_source_polarization.reference import SourcePolarizationResult, run
from neuron_sim.actuation.drives.drive_source_polarization import reference as drive_source_polarization
from tests.support import compiled


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from tests.support.kernel_contract_checks import simulator_only

    compiler = compiled.namespace() if request.param == 'trn2' else None

    def execute(leaf, state, frame):
        chunks = []
        for batch, args in enumerate(leaf.batches(state)):
            if compiler is None:
                with simulator_only():
                    outputs = leaf.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}_{batch}'
                folder.mkdir()
                neff, outputs = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            chunks.append(outputs)
        return SourcePolarizationResult(*(np.concatenate(parts).reshape(-1, parts[0].shape[-1])[:state.nenv]
                                          for parts in zip(*chunks, strict=True)))

    return execute


def _compare(actual, reference, state, slots, steps, expected_history):
    gross = np.zeros_like(state.previous, dtype=float)
    listed = np.zeros(state.requested_power.shape[1], bool)
    for group, row in enumerate(slots):
        members = [index for index in row if index >= 0]
        listed[members] = True
        gross[:, group] = abs(state.requested_power[:, members].astype(float)).sum(axis=1)
        demand = state.requested_power[:, members]
        unchanged = np.sign(demand) != np.sign(reference.unmet_power[:, group, None])
        np.testing.assert_array_equal(actual.electrical_power[:, members][unchanged], demand[unchanged])
    previous = expected_history.astype(float)
    scales = dict(bus_power=gross, unmet_power=gross + abs(reference.bus_power),
                  capacitor_power=abs(previous * reference.current) + previous**2 / state.polarization_resistance)
    maximum = 0.
    for name in reference._fields:
        got, want = getattr(actual, name), getattr(reference, name)
        assert got.dtype == np.float32 and got.shape == want.shape and np.isfinite(got).all()
        bound = 16 * np.finfo(np.float32).eps * (1 + scales.get(name, abs(want.astype(float))))
        ratio = abs(got.astype(float) - want) / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (steps, name, worst, got[worst], want[worst], ratio[worst])
        maximum = max(maximum, ratio[worst])
    np.testing.assert_array_equal(actual.electrical_power[:, ~listed], 0)
    frozen = state.timestep == 0
    np.testing.assert_array_equal(actual.history[frozen], state.previous[frozen])
    disconnected = reference.current == 0
    for field in ('current', 'bus_power', 'source_power'):
        np.testing.assert_array_equal(getattr(actual, field)[disconnected], 0)


def _exercise(launch, slots, previous, loads, **options):
    from neuron_sim.actuation.drives.drive_source_polarization import kernel as device

    params = dict(timestep=.125, open_voltage=24, resistance=.5, polarization_resistance=2,
                  time_constant=.5, voltage_min=16, voltage_max=28, discharge_limit=12, charge_limit=6)
    history = expected_history = np.asarray(previous, np.float32)
    leaf = device.build(nu=np.shape(loads[0])[1], group_slots=slots)
    assert leaf.writes == SourcePolarizationResult._fields
    for frame, load in enumerate(loads):
        request = np.asarray(load, np.float32)
        values = {name: np.broadcast_to(np.asarray(value(frame) if callable(value) else value, np.float32),
                                        history.shape) for name, value in (params | options).items()}
        state = SimpleNamespace(nenv=len(load), requested_power=request, previous=history, **values)
        expected = run(request, slots, expected_history, **values)
        actual = launch(leaf, state, frame)
        _compare(actual, expected, state, slots, frame + 1, expected_history)
        history, expected_history = actual.history, expected.history


def test_relaxation(launch):
    _exercise(launch, [[0], [1]], [[3, -2]], [[[0, 0]]] * 3, timestep=lambda frame: [0, .125, 3][frame])


def test_direction_switch(launch):
    _exercise(launch, [[1, 0]], [[0]], [[[75, -12]], [[-92, 7]], [[30, -30]], [[80, 5]]],
              open_voltage=lambda frame: 23 + frame, resistance=lambda frame: frame / 4)


def test_limited_exchange(launch):
    _exercise(launch, [[2, 1, 0], [-1, -1, -1]], [[0, -3], [1, 2], [0, 1]],
              [[[120, -60, 360, 777], [-120, 60, -360, 444], [12, -48, 36, 111]]], timestep=0)


def test_voltage_window(launch):
    _exercise(launch, [[0], [1], [2]], [[0, 0, 0]], [[[900, -900, 900]]],
              voltage_min=[22, 16, 0], voltage_max=[28, 25, 30], discharge_limit=60)


def test_infeasible_and_ideal(launch):
    _exercise(launch, [[0]], np.zeros((7, 1)), [[[10], [-10], [-50], [88], [88], [900], [-48]]],
              voltage_min=[[25], [25], [25], [16], [16], [16], [16]],
              voltage_max=[[28], [28], [28], [22], [22], [28], [28]], resistance=[[.5]] * 4 + [[0]] * 3)


def test_reversed_voltage(launch):
    _exercise(launch, [[0]], [[25], [25], [25]], [[[-3], [3], [-50]]], voltage_min=.25)


def test_tail_history(launch):
    rng = np.random.default_rng(905)
    previous = rng.uniform(-2, 2, (129, 3))
    source = rng.uniform(23, 25, (129, 1))
    loads = rng.integers(-320, 321, (4, 129, 5)) / 2
    _exercise(launch, [[3, -1, 1], [4, 2, 0], [-1, -1, -1]], previous, loads, open_voltage=source,
              resistance=[.25, .75, 0], polarization_resistance=[.25, .5, 1], time_constant=[1, .5, 2])


PARAMETERS = dict(timestep=0.125, open_voltage=24, resistance=0.5, polarization_resistance=2,
                  time_constant=0.5, voltage_min=16, voltage_max=28, discharge_limit=12, charge_limit=6)


@pytest.fixture(scope='module')
def check():
    maxima = {}

    def compare(actual, reference, terms=None):
        dtype = actual.dtype
        reference = np.asarray(reference, dtype=float)
        magnitude = np.abs(reference) if terms is None else terms
        bound = 16 * np.finfo(dtype).eps * (1 + magnitude)
        ratio = np.abs(actual.astype(float) - reference) / bound
        maxima[dtype] = max(maxima.get(dtype, 0), ratio.max(initial=0))
        assert np.all(ratio <= 1), (ratio.max(), actual, reference)

    yield compare


def _current(net, idle, series, vmin, vmax, discharge, charge):
    if not net:
        return 0.
    if not series:
        return min(discharge, max(-charge, net / idle)) if vmin <= idle <= vmax and idle > 0 else 0.
    if net > 0:
        left, right = 0., min(discharge, idle / (2 * series), (idle - vmin) / series)
        if right <= 0:
            return 0.
    else:
        left, right = max(-charge, (idle - vmax) / series), 0.
        if left >= 0 or idle - series * left <= 0:
            return 0.
    for _ in range(80):
        trial = (left + right) / 2
        if trial * (idle - series * trial) < net:
            left = trial
        else:
            right = trial
    voltage = idle - series * right
    return right if vmin <= voltage <= vmax else 0.


def _step(check, request, slots, previous, **options):
    dtype = request.dtype
    params = {name: np.broadcast_to(np.asarray(value, dtype=dtype), previous.shape)
              for name, value in (PARAMETERS | options).items()}
    original = request.copy(), previous.copy()
    result = drive_source_polarization.run(request, slots, previous, **params)
    np.testing.assert_array_equal(request, original[0])
    np.testing.assert_array_equal(previous, original[1])
    assert not np.shares_memory(result.history, previous)
    for field in result:
        assert field.dtype == dtype and np.isfinite(field).all()
        assert field.shape == (request.shape if field is result.electrical_power else previous.shape)

    allocated = np.zeros(request.shape)
    current, voltage, loss, stored, history, power, total, gross = (np.zeros(previous.shape) for _ in range(8))
    for env, group in np.ndindex(previous.shape):
        key = env, group
        dt, source, series, branch, tau, vmin, vmax, discharge, charge = (
            float(value[key]) for value in params.values())
        start = float(previous[key])
        drives = [axis for axis in slots[group] if axis >= 0]
        values = [float(request[env, axis]) for axis in drives]
        net = math.fsum(values)
        total[key], gross[key] = net, sum(map(abs, values))
        amps = _current(net, source - start, series, vmin, vmax, discharge, charge)
        current[key] = amps
        voltage[key] = source - start - series * amps
        power[key] = amps * voltage[key]
        loss[key] = series * amps**2 + start**2 / branch
        stored[key] = start * amps - start**2 / branch
        history[key] = branch * amps + (start - branch * amps) * math.exp(-dt / tau)
        directional = sum(value for value in values if value * net > 0)
        for axis, value in zip(drives, values, strict=True):
            if value * net > 0:
                allocated[env, axis] = value - (net - power[key]) * (value / directional)
            else:
                allocated[env, axis] = value
                assert result.electrical_power[env, axis] == value
        if not amps:
            assert result.current[key] == result.bus_power[key] == 0

    source_power = params['open_voltage'].astype(float) * current
    check(result.electrical_power, allocated)
    check(result.current, current)
    check(result.bus_voltage, voltage)
    check(result.bus_power, power, gross)
    check(result.source_power, source_power)
    check(result.loss, loss)
    check(result.capacitor_power, stored, abs(previous.astype(float) * current) + previous.astype(float)**2 /
          params['polarization_resistance'])
    check(result.unmet_power, total - power, gross + abs(power))
    check(result.history, history)
    check(result.bus_voltage * result.current, power)
    check(result.bus_power + result.loss + result.capacitor_power, source_power,
          abs(power) + loss + abs(stored))
    for group, row in enumerate(slots):
        index = [axis for axis in row if axis >= 0]
        check(result.electrical_power[:, index].sum(axis=1), power[:, group], gross[:, group])
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('amps', [3, -2])
def test_step_and_relaxation(dtype, check, amps):
    state = np.zeros((1, 1), dtype=dtype)
    for frame in range(1, 17):
        load = amps if frame <= 8 else 0
        request = load * (24 - state - 0.5 * load)
        result = _step(check, request, [[0]], state, voltage_max=32)
        check(result.current, load)
        peak = 2 * amps * (1 - math.exp(-min(frame, 8) / 4))
        state = result.history
        check(state, peak * math.exp(-max(frame - 8, 0) / 4))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_polarization_reaches_voltage_limit(dtype, check):
    state = np.zeros((1, 1), dtype=dtype)
    for _ in range(8):
        result = _step(check, -2 * (25 - state), [[0]], state)
        state = result.history
    assert result.bus_voltage.item() == 28
    assert -2 < result.current.item() < 0
    assert result.unmet_power.item() < 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('watts,options,amps,volts', [
    (46, {}, 2, 23), (-50, {}, -2, 25), (0, {}, 0, 24),
    (900, {}, 12, 18), (-900, {}, -6, 27),
    (900, {'voltage_min': 22}, 4, 22), (-900, {'voltage_max': 25}, -2, 25),
    (900, {'voltage_min': 0, 'discharge_limit': 60}, 24, 12),
    (900, {'resistance': 0}, 12, 24), (-48, {'resistance': 0}, -2, 24),
    (10, {'voltage_min': 25}, 0, 24), (-10, {'voltage_min': 25}, 0, 24),
    (-50, {'voltage_min': 25}, -2, 25), (10, {'voltage_max': 22}, 0, 24),
    (88, {'voltage_max': 22}, 4, 22), (88, {'voltage_max': 22, 'resistance': 0}, 0, 24),
    (88, {'discharge_limit': 0}, 0, 24), (-50, {'charge_limit': 0}, 0, 24),
])
def test_operating_points(dtype, check, watts, options, amps, volts):
    request = np.array([[watts]], dtype=dtype)
    result = _step(check, request, [[0]], np.zeros_like(request), **options)
    assert result.current.item() == amps
    assert result.bus_voltage.item() == volts
    assert result.unmet_power.item() == watts - amps * volts


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [1, -1])
def test_exchange(dtype, check, direction):
    request = direction * np.array([[120, -60, 360, 777], [12, -48, 36, 444]], dtype=dtype)
    previous = np.array([[0, -3], [1, 2]], dtype=dtype)
    result = _step(check, request, [[2, 1, 0], [-1, -1, -1]], previous, timestep=0)
    np.testing.assert_array_equal(result.history, previous)
    np.testing.assert_array_equal(result.electrical_power[:, 3], 0)
    np.testing.assert_array_equal(result.electrical_power[1, :3], request[1, :3])
    np.testing.assert_array_equal(result.bus_power[:, 1], 0)
    assert result.electrical_power[0, 2] == 3 * result.electrical_power[0, 0]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_groups(dtype, check):
    previous = np.array([[1, -2]], dtype=dtype)
    result = _step(check, np.empty((1, 0), dtype), np.empty((2, 0), int), previous)
    np.testing.assert_array_equal(result.bus_voltage, [[23, 26]])
    np.testing.assert_array_equal(result.loss, [[0.5, 2]])
    check(result.history, previous.astype(float) * math.exp(-0.25))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_source_disconnected(dtype, check):
    request = np.array([[60, -10, 30], [-60, 10, -30]], dtype=dtype)
    previous = np.array([[2], [-2]], dtype=dtype)
    result = _step(check, request, [[0, 1, 2]], previous, discharge_limit=0, charge_limit=0)
    np.testing.assert_array_equal(result.source_power, 0)
    np.testing.assert_array_equal(result.unmet_power, [[80], [-80]])
    check(result.electrical_power, [[20 / 3, -10, 10 / 3], [-20 / 3, 10, -10 / 3]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reversed_idle_voltage(dtype, check):
    request = np.array([[-3], [3], [-50]], dtype=dtype)
    previous = np.full_like(request, 25)
    result = _step(check, request, [[0]], previous, voltage_min=0.25)
    check(result.current, [[-1 - math.sqrt(7)], [0], [-6]])
    assert result.bus_voltage[1, 0] == -1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('slots', [[[0, 0]], [[-2]], [[1]], [[0.5]]])
def test_invalid_slots(dtype, slots):
    state = np.zeros((1, 1), dtype=dtype)
    with pytest.raises(ValueError):
        drive_source_polarization.run(state, slots, state, **PARAMETERS)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_multiframe(dtype, check, nenv):
    rng = np.random.default_rng(905)
    slots = [[3, -1, 1], [4, 2, 0], [-1, -1, -1]]
    state = rng.uniform(-2, 2, (nenv, 3)).astype(dtype)
    source = rng.uniform(23, 25, (nenv, 1))
    for _ in range(12):
        request = rng.integers(-320, 321, (nenv, 5)).astype(dtype) / 2
        result = _step(check, request, slots, state, open_voltage=source, resistance=[0.25, 0.75, 0],
                       polarization_resistance=[0.25, 0.5, 1], time_constant=[1, 0.5, 2])
        state = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('options', [dict(voltage_min=30), dict(time_constant=0), dict(charge_limit=-1),
                                     dict(resistance=np.inf), dict(polarization_resistance=0), dict(timestep=-1)])
def test_invalid_parameters(dtype, options):
    state = np.zeros((1, 1), dtype=dtype)
    with pytest.raises(ValueError):
        drive_source_polarization.run(state, [[0]], state, **(PARAMETERS | options))
