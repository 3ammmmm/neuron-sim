"""Independent scalar circuit, sorted allocation and work balances; float32 bus trajectories shared by simulator
and compiler-side checks; and compiling each physical input batch to inspect real trn2 BIR simulation outputs.
"""

import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_dc_bus import reference as drive_dc_bus
from neuron_sim.actuation.drives.drive_dc_bus import reference as numpy_ref
from tests.support import compiled as compiled_support


def _case(dtype, forces, **options):
    count = len(forces)
    state = dict(actuator_moment=np.ones((1, count, 1), dtype), qvel=np.ones((1, 1), dtype),
                 candidate_force=np.array([forces], dtype), group_slots=[list(range(count))],
                 energy=np.array([[50]], dtype), capacity=100, timestep=1, open_voltage=12,
                 resistance=1, drive_budget=100, regen_budget=100)
    state.update(options)
    return state


def _reference(state):
    moment, speed, command, initial = (state[name].astype(float) for name in
                                       ('actuator_moment', 'qvel', 'candidate_force', 'energy'))
    dtype = state['energy'].dtype

    def values(name, shape):
        return np.broadcast_to(np.asarray(state.get(name, 1), dtype), shape).astype(float)

    efficiency, recovery = (values(name, command.shape) for name in ('drive_efficiency', 'regen_efficiency'))
    enabled = np.broadcast_to(state.get('enabled', True), command.shape)
    parameters = [values(name, initial.shape) for name in
                  ('capacity', 'timestep', 'open_voltage', 'resistance', 'drive_budget', 'regen_budget')]
    velocity, force, electrical = (np.zeros_like(command) for _ in range(3))
    voltage, current, power, loss, storage, energy = (np.zeros_like(initial) for _ in range(6))
    for env, group in np.ndindex(initial.shape):
        key = env, group
        capacity, dt, source, ohms, drive, regen = (float(param[key]) for param in parameters)
        requests = {}
        for motor in state['group_slots'][group]:
            if motor < 0 or not enabled[env, motor]:
                continue
            slot = env, motor
            velocity[slot] = math.fsum(arm * rate for arm, rate in zip(moment[slot], speed[env], strict=True))
            force[slot] = command[slot]
            work = velocity[slot] * force[slot]
            requests[slot] = work * recovery[slot] if work < 0 else work / efficiency[slot]
        net = math.fsum(requests.values())
        sign = 1 if net >= 0 else -1
        available = initial[key] if sign > 0 else capacity - initial[key]
        amps = available / (source * dt)
        if sign > 0 and ohms:
            amps = min(amps, source / (2 * ohms))
        limit = min(drive if sign > 0 else regen, source * amps - sign * ohms * amps**2)
        if abs(net) > limit:
            ordered = sorted((sign * watts, slot) for slot, watts in requests.items() if sign * watts > 0)
            pool = limit + math.fsum(abs(watts) for watts in requests.values() if sign * watts < 0)
            for rank, (watts, slot) in enumerate(ordered):
                award = min(watts, pool / (len(ordered) - rank))
                force[slot] *= award / watts
                pool -= award
        for slot in requests:
            work = velocity[slot] * force[slot]
            electrical[slot] = work * recovery[slot] if work < 0 else work / efficiency[slot]
        power[key] = sign * min(abs(net), limit)
        half = source / 2
        voltage[key] = half + math.sqrt(max(0, half**2 - ohms * power[key]))
        current[key] = power[key] / voltage[key]
        loss[key] = current[key] ** 2 * ohms
        storage[key] = power[key] + loss[key]
        energy[key] = min(capacity, max(0, initial[key] - dt * storage[key]))
    terms = np.where(force[..., None] != 0, moment, 0) * force[..., None]
    return (velocity, force, terms.sum(axis=1), velocity * force, electrical, power, voltage, current,
            loss, storage, energy), terms


def _check(state):
    expected, terms = _reference(state)
    result = drive_dc_bus.run(**state)
    dtype = state['energy'].dtype
    ratios = []

    def compare(actual, target, scale=None):
        if scale is None:
            scale = np.abs(target)
        bound = 16 * np.finfo(dtype).eps * (scale + 1)
        ratio = np.max(np.abs(actual.astype(float) - target) / bound, initial=0)
        assert ratio <= 1, (ratio, actual, target)
        ratios.append(ratio)

    dt = np.asarray(state['timestep'], dtype).astype(float)
    scales = {'qfrc_actuator': np.abs(terms).sum(axis=1),
              'energy': state['energy'].astype(float) + dt * np.abs(expected[9])}
    for name, actual, target in zip(result._fields, result, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == dtype
        compare(actual, target, scales.get(name))
    for group, row in enumerate(state['group_slots']):
        indices = [index for index in row if index >= 0]
        compare(result.electrical_power[:, indices].astype(float).sum(axis=1), expected[5][:, group],
                np.abs(expected[4][:, indices]).sum(axis=1))
    compare(result.bus_voltage.astype(float) * result.current, expected[5])
    compare(result.bus_power.astype(float) + result.loss, expected[9], np.abs(expected[5]) + expected[8])
    compare(state['energy'].astype(float) - result.energy, dt * expected[9], state['energy'] + expected[10])
    compare((state['qvel'].astype(float) * result.qfrc_actuator).sum(axis=1), expected[3].sum(axis=1),
            np.abs(expected[3]).sum(axis=1))
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('command, watts, volts, amps, remaining', [
    (20, 20, 10, 2, 26), (-28, -28, 14, -2, 74), (0, 0, 12, 0, 50), (60, 35, 7, 5, 0),
])
def test_single_circuit(dtype, command, watts, volts, amps, remaining):
    result = _check(_case(dtype, [command], energy=np.array([[60 if command == 60 else 50]], dtype)))
    assert result.bus_power.item() == watts
    assert result.bus_voltage.item() == volts
    assert result.current.item() == amps
    assert result.energy.item() == remaining


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_maximum_transfer(dtype):
    result = _check(_case(dtype, [100], energy=np.array([[90]], dtype)))
    assert result.bus_voltage.item() == 6
    assert result.actuator_force.item() == result.loss.item() == 36
    assert result.energy.item() == 18


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_budgets_and_reversal(dtype):
    state = _case(dtype, [15, -5, -4, 2], group_slots=[[0, 1], [2, 3]],
                  energy=np.array([[6, 10]], dtype), drive_budget=[0, 4], regen_budget=[5, 0])
    first = _check(state)
    np.testing.assert_array_equal(first.actuator_force, [[5, -5, -2, 2]])
    np.testing.assert_array_equal(first.energy, state['energy'])
    state['energy'] = first.energy
    state['qvel'] *= -1
    second = _check(state)
    np.testing.assert_array_equal(second.bus_power, [[-5, 2]])
    assert second.energy[0, 0] > 6 and second.energy[0, 1] < 10


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [1, -1])
def test_redistribution(dtype, direction):
    command = direction * np.array([1, 5, 8, 20, 32, -4], dtype)
    state = _case(dtype, command, drive_budget=28, regen_budget=28, resistance=0)
    result = _check(state)
    np.testing.assert_array_equal(result.actuator_force, direction * np.array([[1, 5, 8, 9, 9, -4]]))
    assert result.energy.item() == 50 - direction * 28


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('initial, command, actual', [
    (0, [8, -10], [4, -10]), (100, [2, -12], [2, -5]), (0, [4, -10], [4, -10]),
    (100, [4, -10], [4, -10]), (0, [8, 0], [0, 0]), (100, [-8, 0], [0, 0]),
])
def test_endpoint_local_exchange(dtype, initial, command, actual):
    state = _case(dtype, command, energy=np.array([[initial]], dtype), drive_efficiency=0.8, regen_efficiency=0.5)
    result = _check(state)
    np.testing.assert_array_equal(result.actuator_force, [actual])
    assert result.energy.item() == initial and result.current.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('initial, direction, final', [(12, 1, 0), (88, -1, 100)])
def test_two_steps(dtype, initial, direction, final):
    state = _case(dtype, [direction * 75], energy=np.array([[initial]], dtype), timestep=0.5)
    first = _check(state)
    assert state['energy'].item() == initial and first.energy.item() == final
    assert first.actuator_force.item() == (20 if direction > 0 else -28)
    state['energy'] = first.energy
    second = _check(state)
    assert second.energy.item() == final and second.actuator_force.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stall_disabled_and_unlisted(dtype):
    state = _case(dtype, [7, np.nan, np.inf, 8], group_slots=[[1, 0, 3], [-1, -1, -1]],
                  actuator_moment=np.array([[[2, -1], [np.nan, 0], [0, np.inf], [1, 0]]], dtype),
                  qvel=np.array([[1, 2]], dtype), enabled=[True, False, True, True],
                  energy=np.array([[0, 5]], dtype))
    result = _check(state)
    np.testing.assert_array_equal(result.actuator_force, [[7, 0, 0, 0]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[14, -7]])
    np.testing.assert_array_equal(result.energy, state['energy'])
    np.testing.assert_array_equal(result.bus_voltage, [[12, 12]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed_supplies(dtype, nenv):
    rng = np.random.default_rng(57)
    state = _case(dtype, [], actuator_moment=rng.integers(-3, 4, (nenv, 7, 3)).astype(dtype),
                  qvel=rng.integers(-4, 5, (nenv, 3)).astype(dtype),
                  candidate_force=rng.uniform(-5, 5, (nenv, 7)).astype(dtype),
                  group_slots=[[3, 1, 5, 6], [4, -1, 0, 2]], enabled=rng.random((nenv, 7)) > 0.2,
                  energy=rng.uniform(0, 100, (nenv, 2)).astype(dtype), open_voltage=[20, 16],
                  resistance=[0.2, 0.4], drive_budget=rng.uniform(4, 30, (nenv, 2)).astype(dtype),
                  regen_budget=[15, 9], timestep=0.25, drive_efficiency=0.85,
                  regen_efficiency=np.linspace(0.55, 0.95, 7, dtype=dtype))
    first = _check(state)
    state['enabled'][-1] = False
    second = _check(state)
    for before, after in zip(first, second, strict=True):
        np.testing.assert_array_equal(before[:-1], after[:-1])
    np.testing.assert_array_equal(second.energy[-1], state['energy'][-1])
    np.testing.assert_array_equal(second.actuator_force[-1], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name, value', [('group_slots', [[0, 0]]), ('group_slots', [[1]]), ('enabled', 1),
                                         ('open_voltage', 0), ('timestep', 0), ('capacity', 49), ('resistance', -1),
                                         ('drive_budget', np.nan), ('regen_budget', -1), ('drive_efficiency', 0),
                                         ('regen_efficiency', 1.1)])
def test_invalid(dtype, name, value):
    with pytest.raises(ValueError):
        drive_dc_bus.run(**_case(dtype, [1], **{name: value}))


CASES = ('draw', 'return', 'peak', 'empty', 'full', 'zero', 'stall', 'disabled', 'exchange', 'reverse',
         'redistribute', 'recover', 'efficiency', 'reorder', 'tail', 'history', 'charge', 'mixed')


def state_for(case):
    nenv = {'tail': 129, 'mixed': 137, 'reorder': 13, 'history': 7, 'charge': 7}.get(case, 1)
    moment = np.zeros((nenv, 6, 2), np.float32)
    moment[:, :, 0] = 1
    force = np.zeros((nenv, 6), np.float32)
    energy = np.full((nenv, 2), 50, np.float32)
    enabled = np.ones_like(force, bool)
    state = dict(actuator_moment=moment, qvel=np.ones((nenv, 2), np.float32), candidate_force=force,
                 group_slots=[[0, 1, 2, -1, -1, -1], [3, 4, 5, -1, -1, -1]], energy=energy, capacity=100,
                 timestep=1, open_voltage=12, resistance=1, drive_budget=100, regen_budget=100, enabled=enabled)
    if case in ('draw', 'return', 'peak'):
        force[:, 0] = {'draw': 20, 'return': -28, 'peak': 90}[case]
        if case == 'peak':
            state.update(capacity=200)
            energy[:] = 150
    elif case in ('empty', 'full', 'exchange', 'zero'):
        force[:] = [8, -10, 0, 2, -12, 0]
        state.update(drive_efficiency=.8, regen_efficiency=.5)
        if case == 'zero':
            state.update(drive_budget=0, regen_budget=0)
        else:
            energy[:] = {'empty': 0, 'full': 100, 'exchange': [0, 100]}[case]
    elif case in ('disabled', 'stall'):
        force[:] = [7, np.nan, np.inf, 8, -4, 0]
        enabled[:, 1] = False
        enabled[:, 3:] = case != 'disabled'
        moment[:, 0] = [1, -1]
        moment[:, 1:3] = np.nan
        state['group_slots'][0][2] = -1
    elif case in ('redistribute', 'recover'):
        force[:] = np.array([1, 5, 8, 20, 32, -4]) * (1 if case == 'redistribute' else -1)
        state.update(group_slots=[list(range(6)), [-1] * 6], resistance=0, drive_budget=28, regen_budget=28)
    elif case in ('history', 'charge'):
        energy[:] = 12 if case == 'history' else 88
        force[:] = 75 if case == 'history' else -75
        state.update(timestep=.5)
    elif case == 'mixed':
        rng = np.random.default_rng(157)
        moment[:] = rng.integers(-2, 3, moment.shape)
        state['qvel'][:] = rng.integers(-3, 4, (nenv, 2))
        force[:] = rng.uniform(-5, 5, force.shape)
        energy[:] = rng.uniform(0, 100, energy.shape)
        enabled[:] = rng.random(force.shape) > .2
        state.update(open_voltage=[20, 16], resistance=[.2, .4], drive_budget=rng.uniform(4, 30, energy.shape),
                     regen_budget=[15, 9], timestep=.25, drive_efficiency=.85,
                     regen_efficiency=np.linspace(.55, .95, 6, dtype=np.float32))
    else:
        force[:] = [2, 9, 25, -3, -11, -30]
        moment[:, 2, 1] = 1
        moment[:, 4, 1] = -2
        force[:, 0] += np.arange(nenv) / 16
        state.update(drive_budget=[11, 17], regen_budget=[7, 9], resistance=[0, .3], timestep=.125)
        if case == 'efficiency':
            state.update(drive_efficiency=[.75, .8, .6, .9, .7, .5], regen_efficiency=.85)
    return state


def check(state, actual, expected, step):
    slots = np.asarray(state['group_slots'])
    active = state['enabled'] & np.isin(np.arange(state['candidate_force'].shape[1]), slots)
    np.testing.assert_array_equal(actual.active, active, strict=True)
    limited = active & (expected.actuator_force != state['candidate_force'])
    np.testing.assert_array_equal(actual.limited, limited, strict=True)
    unchanged = ~limited
    np.testing.assert_array_equal(actual.actuator_force[unchanged], expected.actuator_force[unchanged])
    endpoints = (expected.energy == 0) | (expected.energy == state['capacity']) | (expected.bus_power == 0)
    np.testing.assert_array_equal(actual.energy[endpoints], expected.energy[endpoints])
    idle = expected.bus_power == 0
    np.testing.assert_array_equal(actual.bus_voltage[idle], expected.bus_voltage[idle])
    moment = np.where(active[..., None], state['actuator_moment'], 0).astype(float)
    scales = {'qfrc_actuator': np.abs(moment * expected.actuator_force[..., None]).sum(axis=1),
              'actuator_velocity': np.abs(moment * state['qvel'][:, None]).sum(axis=2),
              'energy': state['energy'].astype(float) + state['timestep'] * np.abs(expected.storage_power)}
    worst = (0., '', 0)
    for name, target in zip(expected._fields, expected, strict=True):
        got = getattr(actual, name)
        assert got.shape == target.shape and got.dtype == target.dtype == np.float32
        assert np.isfinite(got).all()
        bound = 16 * np.finfo(np.float32).eps * (scales.get(name, np.abs(target.astype(float))) + 1)
        if name == 'energy':
            bound *= step
        ratio = np.abs(got.astype(float) - target) / bound
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, got[index], target[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))


def trajectory(case, launch):
    from neuron_sim.actuation.drives.drive_dc_bus import kernel as bus

    state = state_for(case)
    kernel = bus.build(bus.BusSpec(6, 2, 2, 6))
    history = state['energy'].copy()
    for step in range(1, 4 if case in ('reverse', 'reorder', 'tail', 'history', 'charge') else 2):
        if step == 2 and case in ('reverse', 'tail', 'reorder'):
            state['candidate_force'] *= -1
        if step == 3 and case in ('tail', 'reorder'):
            state['group_slots'] = [[5, -1, 1, 3, -1, -1], [2, 4, -1, 0, -1, -1]]
            state['enabled'][-1, 1] = False
        expected = numpy_ref.run(**dict(state, energy=history))
        original = state['energy'].copy()
        actual = launch(kernel, bus.bind(**state))
        np.testing.assert_array_equal(state['energy'], original)
        check(dict(state, energy=history), actual, expected, step)
        state['energy'], history = actual.energy, expected.energy
    return actual


def simulate(kernel, data):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate(data)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_bus(case):
    result = trajectory(case, simulate)
    if case in ('redistribute', 'recover'):
        direction = 1 if case == 'redistribute' else -1
        np.testing.assert_array_equal(result.actuator_force, direction * np.array([[1, 5, 8, 9, 9, -4]]))


@pytest.mark.simulator
@pytest.mark.parametrize('direction', [1, -1])
def test_single_motor(direction):
    from neuron_sim.actuation.drives.drive_dc_bus import kernel as bus
    from tests.support import kernel_contract_checks as _testing

    args = (np.ones((1, 1, 1), np.float32), np.ones((1, 1), np.float32), np.array([[75 * direction]], np.float32),
            [[0]], np.array([[12 if direction == 1 else 88]], np.float32), 100, .5, 12, 1, 100, 100)
    with _testing.simulator_only():
        result = bus.run(*args)
    assert result.energy.item() == (0 if direction == 1 else 100)
    assert result.actuator_force.item() == (20 if direction == 1 else -28)


@pytest.fixture(scope='module')
def compiler():
    return compiled_support.fresh()


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled_bus(case, compiler, tmp_path):
    batches = count()

    def launch(kernel, data):
        chunks = {name: [] for name in kernel.writes}
        for args in kernel.batches(data):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for name, output in zip(kernel.writes, outputs, strict=True):
                host = getattr(data, name)
                if host.dtype == np.bool_:
                    assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
                else:
                    assert output.dtype == np.float32
                chunks[name].append(output.reshape(-1, *host.shape[1:]).astype(host.dtype, copy=False))
        return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})

    trajectory(case, launch)
