"""Scalar circuit accounts and independent history tracking by identity, and independent histories on one NKI
build and its physical trn2 graph.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.drives.power_group_batch import reference as power_group_batch
from neuron_sim.actuation.drives.power_group_batch import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _case(dtype, groups, owners, forces, **params):
    nenv, nu = np.shape(owners)
    inputs = dict(actuator_moment=np.ones((nenv, nu, 1), dtype), qvel=np.ones((nenv, 1), dtype),
                  candidate_force=np.asarray(forces, dtype), group_id=np.asarray(groups, np.int64),
                  actuator_group=np.asarray(owners, np.int64), initial_energy=32, capacity=64,
                  timestep=0.5, open_voltage=12, resistance=0, drive_budget=100, regen_budget=100)
    inputs.update(params)
    return inputs


def _check(actual, expected, scale=None, dtype=None):
    expected = np.asarray(expected, float)
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(dtype or actual.dtype).eps * (scale + 1)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1, (actual, expected, ratio)
    return ratio


def _settle(requests, energy, capacity, dt, voltage, resistance, drive, regen):
    net = math.fsum(requests)
    sign = 1 if net > 0 else -1
    room = energy if sign > 0 else capacity - energy
    room_limit = room / (voltage * dt)
    current_limit = room_limit
    if sign > 0 and resistance:
        current_limit = min(current_limit, voltage / (2 * resistance))
    terminal_limit = current_limit * (voltage - sign * resistance * current_limit)
    budget = min(drive if sign > 0 else regen, terminal_limit)
    accepted = requests.copy()
    if abs(net) > budget:
        pool = budget + sum(abs(power) for power in requests if power * sign < 0)
        ordered = sorted((abs(power), index) for index, power in enumerate(requests) if power * sign > 0)
        for rank, (amount, index) in enumerate(ordered):
            share = min(amount, pool / (len(ordered) - rank))
            accepted[index] = sign * share
            pool -= share
    power = math.fsum(accepted)
    terminal = voltage / 2 + math.sqrt((voltage / 2)**2 - resistance * power)
    current = power / terminal
    loss = resistance * current**2
    end = energy - dt * (power + loss)
    if current_limit == room_limit and terminal_limit <= min(abs(net), budget):
        end = 0 if sign > 0 else capacity
    return accepted, (power, terminal, current, loss, voltage * current, end)


def _verify(inputs, history):
    result = power_group_batch.run(**inputs)
    groups, owners = inputs['group_id'], inputs['actuator_group']
    forces = inputs['candidate_force']
    dtype = forces.dtype
    bus = result.bus
    for field in (*result.entry[1:], *result.state[1:], *bus, *result[4:]):
        assert field.dtype == dtype
    for state in (result.entry, result.state):
        np.testing.assert_array_equal(state.group_id, groups)
    for actual, target in zip(result.state[1:], (bus.energy, bus.bus_voltage, bus.current), strict=True):
        np.testing.assert_array_equal(actual, target)
    params = [np.broadcast_to(np.asarray(inputs[name], dtype), groups.shape).astype(float) for name in
              ('initial_energy', 'capacity', 'timestep', 'open_voltage', 'resistance', 'drive_budget', 'regen_budget')]
    reset = np.broadcast_to(inputs.get('reset', False), (len(groups),))
    enabled = np.broadcast_to(inputs.get('enabled', True), forces.shape)
    motor, generator = (np.broadcast_to(np.asarray(inputs.get(name, 1), dtype), forces.shape).astype(float)
                        for name in ('drive_efficiency', 'regen_efficiency'))
    velocity, expected_force, electrical = (np.zeros_like(forces, float) for _ in range(3))
    ratios = []
    updated = {}
    for env, row in enumerate(groups):
        claimed = result.source_slot[env]
        claimed = claimed[claimed >= 0]
        assert len(set(claimed)) == len(claimed)
        for slot, identity in enumerate(row):
            key = env, slot
            if identity == -1:
                assert result.source_slot[key] == -1
                assert all(field[key] == 0 for field in (*result.entry[1:], *bus[5:], *result[4:]))
                continue
            initial, capacity, dt, voltage, resistance, drive, regen = (param[key] for param in params)
            default = -1, initial, voltage, 0
            source, start, old_voltage, old_current = default if reset[env] else history.get((env, identity), default)
            assert result.source_slot[key] == source
            for field, expected in zip(result.entry[1:], (start, old_voltage, old_current), strict=True):
                ratios.append(_check(field[key], expected))
            indices = [index for index, owner in enumerate(owners[env]) if owner == identity and enabled[env, index]]
            requests = []
            for index in indices:
                loc = env, index
                velocity[loc] = np.dot(inputs['actuator_moment'][loc].astype(float), inputs['qvel'][env].astype(float))
                shaft = velocity[loc] * forces[loc]
                requests.append(shaft / motor[loc] if shaft > 0 else shaft * generator[loc])
            accepted, account = _settle(requests, start, capacity, dt, voltage, resistance, drive, regen)
            for index, watts in zip(indices, accepted, strict=True):
                loc = env, index
                electrical[loc] = watts
                shaft = watts * motor[loc] if watts >= 0 else watts / generator[loc]
                expected_force[loc] = shaft / velocity[loc] if velocity[loc] else forces[loc]
            power, terminal, current, loss, _, end = account
            updated[env, identity] = slot, end, terminal, current
            for field, expected in zip(bus[5:], account, strict=True):
                ratios.append(_check(field[key], expected))
            draw = dt * sum(max(value, 0) for value in accepted)
            regen_in = dt * sum(max(-value, 0) for value in accepted)
            unmet = dt * sum(max(value, 0) for value in requests) - draw
            rejected = dt * sum(max(-value, 0) for value in requests) - regen_in
            for field, expected in zip(result[4:], (draw, regen_in, unmet, rejected), strict=True):
                ratios.append(_check(field[key], expected))
            net = float(result.draw[key]) - result.regen[key].astype(float)
            ratios.append(_check(net, power * dt, draw + regen_in, dtype))
            ratios.append(_check(bus.energy[key] + net + dt * bus.loss[key],
                                 start, end + draw + regen_in + dt * loss, dtype))
            if not indices or end in (0, capacity):
                assert bus.energy[key] == end
    terms = inputs['actuator_moment'].astype(float) * expected_force[..., None]
    ratios.append(_check(bus.qfrc_actuator, terms.sum(axis=1), np.abs(terms).sum(axis=1)))
    for actual, expected in ((bus.actuator_velocity, velocity), (bus.actuator_force, expected_force),
                             (bus.shaft_power, velocity * expected_force), (bus.electrical_power, electrical)):
        ratios.append(_check(actual, expected))
        np.testing.assert_array_equal(actual[expected == 0], 0)
    return result, updated


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('initial, forces, resistance, drive, regen', [
    (64, [-20, 4, -4], 1, 100, 100),
    (0, [20, -4, 4], 1, 100, 100),
    (32, [2, 40, -4], 1, 16, 100),
    (32, [-2, -40, 4], 1, 100, 16),
    (6, [30, -6, 2], 1, 100, 100),
    (58, [-30, 6, -2], 1, 100, 100),
    (32, [20, -20, 0], 0, 0, 0),
    (32, [80, 20, -4], 1, 100, 100),
    (64, [80, 20, -4], 1, 100, 100),
])
def test_circuit(dtype, initial, forces, resistance, drive, regen):
    inputs = _case(dtype, [[5, 2, -1]], [[5, 5, 5]], [forces], initial_energy=initial,
                   resistance=resistance, drive_budget=drive, regen_budget=regen)
    _verify(inputs, {})


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_migration_and_removal(dtype):
    previous, history = None, {}
    frames = [([44, 9], [44, 44, 9], [20, 0, -28], [32, 16]),
              ([9, 44], [44, 44, 9], [0, 0, 0], [1, 2]),
              ([9, 70, 44], [9, 70, 70], [2, 4, -2], [1, 7, 3]),
              ([-1, 70], [70, 70, 70], [3, 4, -6], [0, 1]),
              ([44, 9, 70], [44, 9, 70], [0, 0, 0], [5, 6, 1])]
    for groups, owners, forces, initial in frames:
        inputs = _case(dtype, [groups], [owners], [forces], initial_energy=initial, previous=previous,
                       resistance=1 if previous is None else 0)
        snapshot = [field.copy() for field in previous] if previous else []
        result, history = _verify(inputs, history)
        if previous:
            for old, saved in zip(previous, snapshot, strict=True):
                np.testing.assert_array_equal(old, saved)
                assert not any(np.shares_memory(old, new) for new in (*result.entry, *result.state))
        previous = result.state
    np.testing.assert_array_equal(previous.energy, [[5, 6, 5.5]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [7, 129])
def test_local_reset(dtype, nenv):
    rows = np.arange(nenv)
    groups = np.where(rows[:, None] % 2 == 0, [8, 1, -1], [1, -1, 8])
    owners = np.where(rows[:, None] % 3 == 0, [1, 1, 8, -1], [8, 1, 1, 8])
    inputs = _case(dtype, groups, owners, np.tile([4, -6, 3, -2], (nenv, 1)),
                   initial_energy=16 + rows[:, None] / 8 + np.arange(3), open_voltage=[8, 10, 12],
                   drive_efficiency=0.5, regen_efficiency=0.75, enabled=rows[:, None] % 5 != 2)
    first, history = _verify(inputs, {})
    reset = np.isin(rows, [0, 3, 127, 128])
    inputs.update(previous=first.state, reset=reset, initial_energy=[8, 16, 32],
                  group_id=groups[:, ::-1], actuator_group=owners[:, ::-1])
    second, history = _verify(inputs, history)
    np.testing.assert_array_equal(second.source_slot[reset], -1)
    inputs.update(previous=second.state, reset=~reset, group_id=groups)
    _verify(inputs, history)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('groups, owners', [([], [-1]), ([2, 8], []), ([-1, -1], [-1, -1])])
def test_empty(dtype, groups, owners):
    _verify(_case(dtype, [groups], [owners], [[3] * len(owners)]), {})


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stall_and_disconnect(dtype):
    inputs = _case(dtype, [[0]], [[0, 0, 0, -1]], [[8, -6, 9, 3]],
                   actuator_moment=np.array([[[2, -1], [-1, 2], [1, 1], [3, 3]]], dtype),
                   qvel=np.array([[2, 4]], dtype), enabled=[True, True, False, True], regen_efficiency=0.5)
    _verify(inputs, {})


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('change', [dict(group_id=[[2, 2]]), dict(actuator_group=[[3, 2]]),
                                    dict(group_id=[[-2, 2]]), dict(reset=[1]), dict(initial_energy=65)])
def test_invalid(dtype, change):
    inputs = _case(dtype, [[1, 2]], [[1, 2]], [[1, 2]])
    previous = power_group_batch.run(**inputs).state
    inputs.update(change)
    with pytest.raises(ValueError):
        power_group_batch.run(**inputs, previous=previous)
    np.testing.assert_array_equal(previous.energy, [[31.5, 31]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_duplicate_history(dtype):
    inputs = _case(dtype, [[1, 2]], [[1, 2]], [[1, 2]])
    previous = power_group_batch.run(**inputs).state
    previous.group_id[0, 1] = 1
    with pytest.raises(ValueError, match='duplicate'):
        power_group_batch.run(**inputs, previous=previous)


def frame(nenv=1):
    return dict(actuator_moment=np.tile(np.array([[1, 0], [1, 0], [1, 0], [1, 0], [1, 0]], 'f'), (nenv, 1, 1)),
                qvel=np.tile(np.array([1, -2], 'f'), (nenv, 1)),
                candidate_force=np.tile(np.array([1, 5, 25, 32, -4], 'f'), (nenv, 1)),
                group_id=np.tile([41, 7, -1], (nenv, 1)), actuator_group=np.full((nenv, 5), 41),
                initial_energy=[32, 20, 16], capacity=64, timestep=.25, open_voltage=16,
                resistance=1, drive_budget=18, regen_budget=18, enabled=np.ones((nenv, 5), bool))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.actuation.drives.power_group_batch import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    spec, data = device.bind(**frame())
    kernel = device.build(spec)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def execute(**params):
        shape, inputs = device.bind(**params)
        assert shape == spec
        return device.unpack(spec, kernel.simulate(inputs))

    if request.param == 'nki':
        def simulate(**params):
            with _testing.simulator_only():
                return execute(**params)

        yield simulate
        return

    from nki import _config

    folder = tmp_path_factory.mktemp('power_groups')
    compiler = compiled_support.namespace()
    inputs, = kernel.batches(data)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*ports):
        for name, value in zip(kernel.reads, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(*inputs), first, strict=True):
        assert_array_equal(actual, expected, strict=True)
    with patch.object(kernel, 'simulate_batch', new=replay):
        yield execute


def check(actual, expected, params, step):
    limit = 16 * np.finfo(np.float32).eps
    bus = expected.bus
    dt = np.broadcast_to(params['timestep'], bus.energy.shape).astype(float)
    moment = params['actuator_moment'].astype(float)
    moment[~params['enabled'] | (params['actuator_group'] < 0)] = 0
    scales = {'qfrc_actuator': abs(moment * bus.actuator_force[..., None]).sum(axis=1),
              'actuator_velocity': abs(moment * params['qvel'][:, None]).sum(axis=2),
              'energy': expected.entry.energy.astype(float) + dt * abs(bus.storage_power)}
    worst = (0., '', 0)

    def compare(got, target, name):
        nonlocal worst
        if isinstance(target, tuple):
            assert got._fields == target._fields
            for key, value, ref in zip(target._fields, got, target, strict=True):
                compare(value, ref, key)
            return
        assert got.shape == target.shape and got.dtype == target.dtype
        if target.dtype != np.float32:
            assert_array_equal(got, target, strict=True)
            return
        assert np.isfinite(got).all(), name
        assert_array_equal(got[target == 0], 0, err_msg=name)
        bound = limit * (scales.get(name, abs(target.astype(float))) + 1)
        if name == 'energy':
            bound *= step
        ratio = abs(got.astype(float) - target) / bound
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, got[index], target[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))

    compare(actual, expected, 'result')
    unchanged = bus.actuator_force == params['candidate_force']
    assert_array_equal(actual.bus.actuator_force[unchanged], bus.actuator_force[unchanged])
    endpoint = (bus.energy == 0) | (bus.energy == params['capacity'])
    assert_array_equal(actual.state.energy[endpoint], bus.energy[endpoint])
    idle = bus.bus_power == 0
    assert_array_equal(actual.state.energy[idle], actual.entry.energy[idle])
    assert_array_equal(actual.bus.bus_voltage[idle], bus.bus_voltage[idle])
    for name in ('draw', 'regen', 'unmet', 'rejected'):
        assert (getattr(actual, name) >= 0).all()
    net = actual.draw.astype(float) - actual.regen
    gross = expected.draw.astype(float) + expected.regen
    assert (abs(net - dt * actual.bus.bus_power) <= limit * (1 + gross + dt * abs(bus.bus_power))).all()
    residual = actual.entry.energy.astype(float) - actual.state.energy - net - dt * actual.bus.loss
    scale = expected.entry.energy.astype(float) + bus.energy + gross + dt * bus.loss
    assert (abs(residual) <= limit * (1 + scale)).all()


def trajectory(launch, frames):
    actual = expected = None
    for step, params in enumerate(frames, 1):
        previous = actual.state if actual else None
        saved = [value.copy() for value in previous] if previous else []
        expected = numpy_ref.run(**params, previous=expected.state if expected else None)
        actual = launch(**params, previous=previous)
        check(actual, expected, params, step)
        if previous:
            for before, after in zip(saved, previous, strict=True):
                assert_array_equal(before, after)
            inherited = actual.source_slot >= 0
            rows, columns = np.nonzero(inherited)
            for entry, old in zip(actual.entry, previous, strict=True):
                assert_array_equal(entry[inherited], old[rows, actual.source_slot[rows, columns]])
    return actual


@pytest.mark.parametrize('direction', [1, -1], ids=['draw', 'regen'])
def test_redistribution(launch, direction):
    params = frame()
    params['candidate_force'] *= direction
    result = trajectory(launch, [params])
    force = direction * result.bus.actuator_force[0]
    assert_array_equal(force[[0, 1, 4]], [1, 5, -4])
    assert force[2] == force[3]
    share = (18 + 4 - 1 - 5) / 2
    assert abs(float(force[2]) - share) <= 16 * np.finfo(np.float32).eps * (abs(share) + 1)


@pytest.mark.parametrize('energy,force', [(0, 90), (64, -90), (4, 90), (60, -90), (32, 100)])
def test_storage(launch, energy, force):
    params = frame()
    params.update(initial_energy=energy, drive_budget=500, regen_budget=500)
    params['candidate_force'][:] = force
    trajectory(launch, [params])


def test_stall_and_empty(launch):
    params = frame(7)
    params['actuator_moment'][:, 0] = [2, 1]
    params['actuator_group'][:, 2:] = [7, -1, 7]
    params['enabled'][:, 4] = False
    params['candidate_force'][:, 3:] = np.nan
    params['actuator_moment'][:, 3:] = np.nan
    params['group_id'][0] = -1
    params['actuator_group'][0] = -1
    params.update(resistance=0, drive_budget=0, regen_budget=0)
    trajectory(launch, [params])


def test_internal_exchange(launch):
    params = frame()
    params.update(drive_budget=0, regen_budget=0, resistance=0, initial_energy=0)
    params['candidate_force'][:] = [7, -1, 2, -8, 0]
    result = trajectory(launch, [params])
    assert result.draw[0, 0] == result.regen[0, 0] == 2.25


def test_old_width(launch):
    params = frame(7)
    old = numpy_ref.PowerGroupState(np.tile([7, 41], (7, 1)), *(np.tile(np.array(values, 'f'), (7, 1))
                                                         for values in ([22, 35], [12, 18], [2, -4])))
    params.update(previous=old, reset=np.arange(7) % 2 == 1)
    params['actuator_group'][:] = -1
    check(launch(**params), numpy_ref.run(**params), params, 1)


@pytest.mark.simulator
@pytest.mark.parametrize('groups,owners', [([3, 7], []), ([], [-1, -1])])
def test_nki_empty_axis(groups, owners):
    from neuron_sim.actuation.drives.power_group_batch import kernel as device
    from tests.support import kernel_contract_checks as _testing

    params = frame()
    params.update(group_id=np.array([groups], np.int64), actuator_group=np.array([owners], np.int64),
                  initial_energy=12, enabled=True, candidate_force=np.ones((1, len(owners)), 'f'),
                  actuator_moment=np.ones((1, len(owners), 2), 'f'))
    expected = numpy_ref.run(**params)
    with _testing.simulator_only():
        actual = device.run(**params)
    for left, right in zip(actual, expected, strict=True):
        if isinstance(left, tuple):
            for got, target in zip(left, right, strict=True):
                assert_array_equal(got, target, strict=True)
        else:
            assert_array_equal(left, right, strict=True)


@pytest.mark.parametrize('nenv', [7, 129])
def test_migration(launch, nenv):
    rows = np.arange(nenv)
    large = 2**63 - 1
    first, second, third = large, large - 1, large - (1 << 42)
    frames = []
    for step, (ids, owners) in enumerate([
            ([first, second, -1], [second, first, first, -1, second]),
            ([second, third, first], [first, second, third, third, first]),
            ([third, -1, second], [second, third, third, second, -1]),
            ([first, second, third], [first, third, second, second, third])]):
        params = frame(nenv)
        params['group_id'][:] = ids
        params['group_id'][1::2] = ids[::-1]
        params['actuator_group'][:] = owners
        params['actuator_group'][::3] = owners[::-1]
        params['candidate_force'] *= (-1)**step
        params['enabled'][2::5, 1] = False
        params['actuator_moment'][:, 2, 1] = 2
        params.update(initial_energy=12 + rows[:, None] / 16 + step, resistance=[0, .2, .4],
                      drive_efficiency=[.8, .75, .6, .9, 1], regen_efficiency=.85,
                      reset=np.isin(rows, [0, 3, 127]) if step == 1 else False)
        frames.append(params)
    result = trajectory(launch, frames)
    assert_array_equal(result.source_slot[result.state.group_id == first], -1)
