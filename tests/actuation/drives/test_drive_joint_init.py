"""Compare every joint initialization output on both execution paths."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_joint_init.reference import COLD, KEEP, POINT, RESTORE, DriveSnapshot, DriveState, run
from neuron_sim.actuation.drives.drive_joint_init import reference as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def inputs(dtype, count=7):
    def batch(values):
        return np.repeat(np.array([values], dtype), count, axis=0)

    rows = np.arange(count)
    identity = 800 + 13 * rows
    episode = np.column_stack((rows + 4, rows + 5))
    delta = rows[:, None].astype(dtype) / 256
    old = DriveState(batch([1, -2, .75]) + delta, batch([42, 48, 24]) + delta, batch([3, 6]) + delta)
    point = DriveState(batch([.25, -.25, .5]), batch([34, 55, 28]), batch([5, 8]))
    order = np.roll(rows[::-1], 1)
    saved = DriveState(batch([.5, -1, -.75]) - delta, batch([41, 39, 25]) + delta, batch([2, 4]) + delta)
    history = DriveSnapshot(identity[order], episode[order], DriveState(*(field[order] for field in saved)))
    return dict(previous=DriveSnapshot(identity, episode.copy(), old), episode=episode, point=point,
                history=history, mode=np.full((count, 2), RESTORE), group=[0, 1, 0], timestep=.25,
                actuator_moment=batch([[1, .5], [2, -1], [-1, 1]]), qvel=batch([2, -1]), voltage=batch([9, -4, -1]),
                resistance=batch([2, 2, 1]), inductance=batch([.5, 0, .25]), torque_constant=batch([1, .5, 1]),
                current_limit=batch([5, 4, 3]), ambient=batch([21, 22, 23]), heat_capacity=batch([4, 5, 2]),
                conductance=batch([1, 0, .5]), onset=batch([40, 40, 40]), cutoff=batch([60, 60, 60]),
                capacity=batch([10, 12]), voltage_limit=batch([8, 6]), drive_budget=batch([7, 10]),
                regen_budget=batch([3, 4]))


def scalar(data, row, prior=None):
    previous = data['previous']
    history = data['history'] or previous
    index = list(history.env_id).index(previous.env_id[row])
    initial = [field[row].astype(float) for field in previous.state]
    updated = [field.copy() for field in initial]
    volts, torque, heat, power = np.zeros((4, 3))
    generalized, bus = np.zeros((2, 2))

    def value(name, axis):
        return float(data[name][row, axis])

    dt = data['timestep']
    for supply, members in enumerate(((0, 2), (1,))):
        mode = data['mode'][row, supply]
        if mode == KEEP:
            continue
        if mode == COLD:
            source = np.zeros(3), data['ambient'][row], data['capacity'][row]
        elif mode == POINT:
            source = [field[row] for field in data['point']]
        elif prior is not None:
            source = prior
        else:
            source = [field[index] for field in history.state]
        energy = initial[2][supply] = float(source[2][supply])
        trial = {}
        for motor in members:
            amps = initial[0][motor] = float(source[0][motor])
            temp = initial[1][motor] = float(source[1][motor])
            speed = sum(float(arm) * float(vel) for arm, vel in zip(
                data['actuator_moment'][row, motor], data['qvel'][row], strict=True))
            maximum = value('voltage_limit', supply)
            volts[motor] = max(-maximum, min(maximum, value('voltage', motor)))
            resistance = value('resistance', motor)
            target = (volts[motor] - speed * value('torque_constant', motor)) / resistance
            inductance = value('inductance', motor)
            if inductance:
                target += (amps - target) * math.exp(-dt * resistance / inductance)
            limit = value('current_limit', motor)
            if temp > 40:
                limit *= max(0, (60 - temp) / 20)
            trial[motor] = max(-limit, min(limit, target))
        watts = {motor: volts[motor] * amps for motor, amps in trial.items()}
        draw = sum(max(0, amount) for amount in watts.values())
        regen = sum(max(0, -amount) for amount in watts.values())
        capacity = value('capacity', supply)
        allowed = min(energy, dt * value('drive_budget', supply))
        room = min(capacity - energy, dt * value('regen_budget', supply))
        for motor, amps in trial.items():
            if watts[motor] > 0 and dt * (draw - regen) > allowed:
                amps *= (allowed + dt * regen) / (dt * draw)
            if watts[motor] < 0 and dt * (regen - draw) > room:
                amps *= (room + dt * draw) / (dt * regen)
            updated[0][motor] = amps
            torque[motor] = amps * value('torque_constant', motor)
            for dof, arm in enumerate(data['actuator_moment'][row, motor]):
                generalized[dof] += float(arm) * torque[motor]
            power[motor] = volts[motor] * amps
            bus[supply] += power[motor]
            heat[motor] = amps * amps * value('resistance', motor)
            temp = initial[1][motor]
            thermal = value('heat_capacity', motor)
            cooling = value('conductance', motor)
            if cooling:
                equilibrium = value('ambient', motor) + heat[motor] / cooling
                temp = equilibrium + (temp - equilibrium) * math.exp(-cooling * dt / thermal)
            else:
                temp += heat[motor] * dt / thermal
            updated[1][motor] = temp
        updated[2][supply] = energy - min(allowed, max(-room, dt * (draw - regen)))
    return initial, updated, (volts, torque, generalized, heat, power, bus)


def check(data, result, prior=None):
    np.testing.assert_array_equal(result.bad_env, False)
    np.testing.assert_array_equal(result.history.env_id, data['previous'].env_id)
    np.testing.assert_array_equal(result.history.episode, np.where(
        data['mode'] == KEEP, data['previous'].episode, data['episode']))
    dtype = data['qvel'].dtype
    peak = 0
    reference = []
    for row in range(len(result.bad_env)):
        start, end, outputs = scalar(data, row, None if prior is None else prior[row])
        reference.append(end)
        for actual, expected in zip(result.initial, start, strict=True):
            assert actual.dtype == dtype
            if prior is None:
                np.testing.assert_array_equal(actual[row], expected)
        for actual, expected in zip((*result.history.state, *result[2:-1]), (*end, *outputs), strict=True):
            assert actual.dtype == dtype
            error = abs(actual[row].astype(float) - expected)
            bound = 16 * np.finfo(dtype).eps * (abs(expected) + 1)
            ratio = np.max(error / bound)
            assert ratio <= 1, (row, actual[row], expected, ratio)
            peak = max(peak, ratio)
    return reference


@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed_two_frames(dtype, count):
    data = inputs(dtype, count)
    data['mode'][:] = np.resize([[RESTORE, POINT], [KEEP, KEEP], [COLD, RESTORE], [POINT, COLD],
                                 [RESTORE, KEEP]], (count, 2))
    data['episode'][data['mode'] != RESTORE] += 100
    first = run(**data)
    reference = check(data, first)
    data.update(previous=first.history, episode=first.history.episode, history=None,
                mode=np.full((count, 2), RESTORE))
    data['voltage'][:] = [3, 1, -2]
    second = run(**data)
    for actual, expected in zip(second.initial, first.history.state, strict=True):
        np.testing.assert_array_equal(actual, expected)
    check(data, second, reference)


def assert_rejected(data, rows):
    result = run(**data)
    bad = np.isin(np.arange(len(result.bad_env)), rows)
    np.testing.assert_array_equal(result.bad_env, bad)
    np.testing.assert_array_equal(result.history.episode[bad], data['previous'].episode[bad])
    for state in (result.initial, result.history.state):
        for actual, original in zip(state, data['previous'].state, strict=True):
            np.testing.assert_array_equal(actual[bad], original[bad])
    for output in result[2:-1]:
        np.testing.assert_array_equal(output[bad], 0)
    return result


def test_episode_isolation(dtype):
    data = inputs(dtype)
    data['episode'][2:4, 0] += 1
    data['mode'][3, 0] = COLD
    data['history'].state.temperature[4, 0] = np.nan
    result = assert_rejected(data, [2])
    np.testing.assert_array_equal(result.initial.current[3], [0, -1 - 3 / 256, 0])
    np.testing.assert_array_equal(result.initial.temperature[3, [0, 2]], [21, 23])
    np.testing.assert_array_equal(result.initial.energy[3], [10, 4 + 3 / 256])
    assert result.history.episode[3, 0] == data['episode'][3, 0]


def test_missing_duplicate_and_unselected(dtype):
    data = inputs(dtype)
    data['history'].env_id[1] = data['history'].env_id[2]
    data['mode'][1] = KEEP
    data['qvel'][1] = np.nan
    data['capacity'][1] = np.nan
    data['previous'].state.temperature[1] = [-1, 2, 3]
    result = assert_rejected(data, [5, 6])
    for output in result[2:-1]:
        np.testing.assert_array_equal(output[1], 0)
    for actual, original in zip(result.history.state, data['previous'].state, strict=True):
        np.testing.assert_array_equal(actual[1], original[1])
        assert not np.shares_memory(actual, original)


@pytest.mark.parametrize(('field', 'bad_value'), [
    ('resistance', 0), ('inductance', -1), ('heat_capacity', 0), ('conductance', -1),
    ('current_limit', -2), ('voltage_limit', 0), ('drive_budget', -1), ('regen_budget', -1),
    ('capacity', 1), ('cutoff', 40), ('ambient', np.inf), ('voltage', np.nan), ('mode', 7),
])
def test_atomic_rejection(dtype, field, bad_value):
    data = inputs(dtype)
    baseline = run(**data)
    data[field][3, 0] = bad_value
    result = assert_rejected(data, [3])
    for actual, expected in zip((*result.history.state, *result[2:-1]),
                                (*baseline.history.state, *baseline[2:-1]), strict=True):
        np.testing.assert_array_equal(actual[~result.bad_env], expected[~result.bad_env])


def test_point_validation(dtype):
    data = inputs(dtype)
    data['mode'][:] = POINT
    amps, temp, energy = data['point']
    amps[0, 0] = -6
    temp[1, 1] = 60
    energy[2, 0] = -1
    energy[3, 1] = 13
    amps[4, 0] = 2
    temp[5, 0] = np.nan
    assert_rejected(data, range(6))
    data['point'] = None
    assert_rejected(data, range(7))


@pytest.mark.parametrize(('speed', 'start', 'expected', 'power'), [
    (0, .5, 0, 2), (10, 9.5, 10, -2), (10, 10, 10, 0), (0, 0, 0, 0),
    (0, 1, .25, 3), (10, 9, 9.75, -3),
])
def test_storage_and_budget_endpoints(dtype, speed, start, expected, power):
    data = inputs(dtype, 1)
    data['history'].state.energy[0, 0] = start
    data['mode'][0, 1] = KEEP
    data['inductance'][:] = 0
    data['qvel'][:] = [speed, 0]
    data['voltage'][:] = [4, 0, 0]
    data['drive_budget'][:] = 3
    result = run(**data)
    assert not result.bad_env[0]
    assert result.bus_power[0, 0] == power
    assert result.history.state.energy[0, 0] == expected
    assert result.history.state.current[0, 0] == power / 4
    assert result.copper_loss[0, 0] == 2 * (power / 4)**2


def test_shared_exchange_at_empty(dtype):
    data = inputs(dtype, 1)
    data['history'].state.energy[0, 0] = 0
    data['inductance'][:] = 0
    data['mode'][0, 1] = KEEP
    data['voltage'][:] = [8, 0, -1]
    result = run(**data)
    assert not result.bad_env[0]
    np.testing.assert_array_equal(result.electrical_power, [[2, 0, -2]])
    np.testing.assert_array_equal(result.actuator_force, [[.25, 0, 2]])
    assert result.history.state.energy[0, 0] == 0


def test_two_loads_share_one_budget(dtype):
    data = inputs(dtype, 1)
    data['qvel'][:] = 0
    data['inductance'][:] = 0
    data['voltage'][:] = [4, 0, 2]
    data['drive_budget'][:] = 6
    data['mode'][0, 1] = KEEP
    data['resistance'][0, 1] = np.nan
    result = run(**data)
    assert not result.bad_env[0]
    np.testing.assert_array_equal(result.electrical_power, [[4, 0, 2]])
    np.testing.assert_array_equal(result.history.state.current, [[1, -2, 1]])
    np.testing.assert_array_equal(result.history.state.energy, [[.5, 6]])
    np.testing.assert_array_equal(result.copper_loss, [[2, 0, 1]])
    np.testing.assert_array_equal(data['history'].state.energy, [[2, 4]])


def test_empty_history_and_invalid_saved_state(dtype):
    data = inputs(dtype)
    data['history'].state.energy[0, 0] = np.inf
    data['history'].state.current[1, 2] = 4
    data['history'].state.temperature[2, 1] = -300
    assert_rejected(data, [0, 5, 6])
    saved = data['history']
    data['history'] = DriveSnapshot(saved.env_id[:0], saved.episode[:0], DriveState(*(arr[:0] for arr in saved.state)))
    data['mode'][0] = [COLD, POINT]
    assert_rejected(data, range(1, 7))


def _compare(data, actual, expected):
    np.testing.assert_array_equal(actual.bad_env, expected.bad_env, strict=True)
    for got, want in zip(actual.history[:2], expected.history[:2], strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
    frozen = (data['mode'] == numpy_ref.KEEP) | expected.bad_env[:, None]
    idle = frozen[:, data['group']]
    peak = 0.

    def check(name, got, want, exact, scale=None):
        nonlocal peak
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_array_equal(np.isposinf(got), np.isposinf(want))
        np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
        exact = np.broadcast_to(exact, want.shape)
        np.testing.assert_array_equal(got[exact].view(np.uint32), want[exact].view(np.uint32), err_msg=name)
        valid = np.isfinite(want) & ~exact
        magnitude = abs(want.astype(float)) if scale is None else scale
        bound = 16 * np.finfo(np.float32).eps * (magnitude[valid] + 1)
        ratio = np.max(abs(got[valid].astype(float) - want[valid]) / bound, initial=0.)
        assert ratio <= 1, (name, ratio)
        peak = max(peak, ratio)

    for name, got, want in zip(expected.initial._fields, actual.initial, expected.initial, strict=True):
        check('initial.' + name, got, want, True)
    energy = expected.history.state.energy
    endpoint = (energy == 0) | (energy == data['capacity'])
    for name, exact in zip(expected.initial._fields, (idle, idle, frozen | endpoint), strict=True):
        check(name, getattr(actual.history.state, name), getattr(expected.history.state, name), exact)
    load = np.abs(data['actuator_moment'].astype(float) * expected.actuator_force[..., None]).sum(axis=1)
    bus = np.zeros_like(expected.bus_power, dtype=float)
    np.add.at(bus.T, data['group'], abs(expected.electrical_power.T))
    for name, exact, scale in zip(expected._fields[2:-1], (True, idle, frozen.all(axis=1)[:, None], idle, idle, frozen),
                                  (None, None, load, None, None, bus), strict=True):
        check(name, getattr(actual, name), getattr(expected, name), exact, scale)


@pytest.fixture(params=['nki', 'trn2'])
def frame(request, tmp_path):
    from neuron_sim.actuation.drives.drive_joint_init import kernel
    from tests.support.kernel_contract_checks import simulator_only

    launches = []

    def compiled(program, *args):
        helper = compiled_support.namespace()
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, result = helper['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size and 0 < program.sbuf_peak <= 212984
        launches.append(program.segment)
        return result

    def execute(data):
        expected = numpy_ref.run(**data)
        if request.param == 'nki':
            with simulator_only():
                actual = kernel.run(**data)
        else:
            start = len(launches)
            actual = kernel.run(**data, launch=compiled)
            assert len(launches) - start == (len(actual.bad_env) + 127) // 128
        _compare(data, actual, expected)
        return actual

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed_continuation(frame, count):
    data = inputs(np.float32, count)
    data['mode'][:] = np.resize([[3, 2], [0, 0], [1, 3], [2, 1], [3, 0]], (count, 2))
    data['episode'][data['mode'] != numpy_ref.RESTORE] += 100
    first = frame(data)
    assert not first.bad_env.any()
    data.update(previous=first.history, episode=first.history.episode, history=None)
    data['mode'][:] = numpy_ref.RESTORE
    data['voltage'][:] = [3, 1, -2]
    second = frame(data)
    for initial, prior in zip(second.initial, first.history.state, strict=True):
        np.testing.assert_array_equal(initial, prior)


@pytest.mark.simulator
@pytest.mark.compiled
def test_identity_migration(frame):
    data = inputs(np.float32, 129)
    data['history'].episode[:] = data['episode'][:] = 2**60 + 11
    data['history'].env_id[:] = 2**56 + np.arange(129)
    data['previous'].env_id[:] = data['history'].env_id
    before = frame(data)
    data['previous'].env_id[[0, 128]] = data['previous'].env_id[[128, 0]]
    after = frame(data)
    assert before.initial.current[0, 0] != before.initial.current[128, 0]
    for old, new in zip((*before.history.state, *before[2:-1]), (*after.history.state, *after[2:-1]), strict=True):
        np.testing.assert_array_equal(new[[128, 0]], old[[0, 128]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_invalid_and_ignored(frame):
    data = inputs(np.float32, 17)
    data['episode'][0, 0] += 1
    data['history'].env_id[1] = data['history'].env_id[2]
    data['previous'].env_id[3] = data['previous'].env_id[4]
    data['mode'][3:5] = numpy_ref.COLD
    data['mode'][5] = numpy_ref.KEEP
    data['qvel'][5] = np.nan
    data['resistance'][6, 0] = 0
    data['history'].state.temperature[10, 2] = np.inf
    data['voltage'][8, 0] = np.nan
    data['mode'][9, 0] = 6
    data['ambient'][10, 2] = -300
    data['episode'][11, 1] = -1
    data['mode'][12, 0] = numpy_ref.KEEP
    data['inductance'][12, 0] = np.nan
    data['previous'].state.current[12, 0] = -0.
    data['history'].state.current[16, 0] = -0.
    data['previous'].env_id[13] = -1
    data['mode'][13] = numpy_ref.COLD
    result = frame(data)
    np.testing.assert_array_equal(np.flatnonzero(result.bad_env), [0, 3, 4, 6, 7, 8, 9, 10, 11, 13, 15, 16])


@pytest.mark.simulator
@pytest.mark.compiled
def test_partial_history_and_small_decay(frame):
    data = inputs(np.float32)
    saved = data['history']
    data['history'] = numpy_ref.DriveSnapshot(saved.env_id[:4], saved.episode[:4],
                                              numpy_ref.DriveState(*(field[:4] for field in saved.state)))
    data['mode'][1:3] = [[1, 0], [2, 2]]
    data['timestep'] = 1e-5
    data['actuator_moment'] = data['actuator_moment'][:, :, :1].copy()
    data['qvel'] = data['qvel'][:, :1].copy()
    data['group'] = [0, 0, 1]
    result = frame(data)
    np.testing.assert_array_equal(np.flatnonzero(result.bad_env), [3])


@pytest.mark.simulator
@pytest.mark.compiled
def test_point_constraints(frame):
    data = inputs(np.float32)
    data['mode'][:] = numpy_ref.POINT
    amps, temperature, energy = data['point']
    amps[0, 0] = -6
    temperature[1, 1] = 60
    energy[2, 0] = -1
    energy[3, 1] = 13
    amps[4, 0] = 2
    temperature[5, 0] = np.nan
    np.testing.assert_array_equal(frame(data).bad_env, np.arange(7) < 6)


@pytest.mark.simulator
@pytest.mark.compiled
def test_absent_sources(frame):
    data = inputs(np.float32)
    saved = data['history']
    data['history'] = numpy_ref.DriveSnapshot(saved.env_id[:0], saved.episode[:0],
                                              numpy_ref.DriveState(*(field[:0] for field in saved.state)))
    data['point'] = None
    data['mode'][:3] = [[1, 0], [2, 1], [0, 0]]
    np.testing.assert_array_equal(frame(data).bad_env, [False, True, False, True, True, True, True])


@pytest.mark.simulator
@pytest.mark.compiled
def test_shared_power_and_endpoints(frame):
    data = inputs(np.float32)
    data['mode'][:, 1] = numpy_ref.KEEP
    data['inductance'][:] = 0
    data['drive_budget'][:] = 3
    data['qvel'][:] = 0
    data['qvel'][[1, 2, 5], 0] = 10
    data['voltage'][:] = [4, 0, 0]
    data['voltage'][6] = [4, 0, 2]
    data['drive_budget'][6] = 6
    data['history'].state.energy[[0, 6, 5, 4, 3, 2, 1], 0] = [.5, 9.5, 10, 0, 1, 9, 2]
    result = frame(data)
    np.testing.assert_array_equal(result.history.state.energy[:4, 0], [0, 10, 10, 0])
    assert (result.electrical_power[6, [0, 2]] > 0).all()


@pytest.mark.simulator
@pytest.mark.compiled
def test_regeneration_at_empty(frame):
    data = inputs(np.float32, 1)
    data['history'].state.energy[0, 0] = 0
    data['inductance'][:] = 0
    data['mode'][0, 1] = numpy_ref.KEEP
    data['voltage'][:] = [8, 0, -1]
    result = frame(data)
    assert result.electrical_power[0, 0] > 0 > result.electrical_power[0, 2]
    assert result.history.state.energy[0, 0] == 0
