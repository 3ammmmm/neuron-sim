"""Replay the reference store with independently routed environments and real device history, and check
independent interval work ledgers for shared elastic stores."""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_energy_store.reference import StoreResult, run
from neuron_sim.actuation.drives.drive_energy_store import reference as drive_energy_store

BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_energy_store import kernel as store

    model = store.StoreSpec(5, 3, 2)
    kernel = store.build(model)
    assert store.build(model) is kernel and 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if request.param == 'nki':
        def simulate(data):
            with _testing.simulator_only():
                return kernel.simulate(data)
        return simulate

    from tests.support import compiled as compiled_support

    batches = count()

    def compiled(data):
        chunks = {name: [] for name in kernel.writes}
        for args in kernel.batches(data):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compiled_support.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for name, tile in zip(kernel.writes, outputs, strict=True):
                assert tile.dtype == (np.int32 if name == 'limited' else np.float32)
                if name == 'limited':
                    assert np.isin(tile, [0, 1]).all()
                chunks[name].append(tile.reshape(128, -1))
        return data.replace(**{name: np.concatenate(parts)[:data.nenv].astype(getattr(data, name).dtype)
                               for name, parts in chunks.items()})
    return compiled


def _reference(data, velocity, history):
    results = []
    for env in range(data.nenv):
        slots = np.full((2, 5), -1, np.int32)
        for group, row in enumerate(slots):
            axes = np.flatnonzero(data.valid[env] & (data.group_id[env] == group))
            row[:len(axes)] = axes
        lane = slice(env, env + 1)
        results.append(run(data.actuator_moment[lane], velocity[lane], data.requested_force[lane], slots,
                           history[lane], data.capacity[lane], data.charge_limit[lane], data.discharge_limit[lane],
                           data.dt[env, 0], charge_efficiency=data.charge_efficiency[lane],
                           discharge_efficiency=data.discharge_efficiency[lane], bypass=data.bypass[lane],
                           reset=data.reset[lane], reset_energy=data.reset_energy[lane]))
    return StoreResult(*(np.concatenate(parts) for parts in zip(*results, strict=True)))


def _check(actual, expected, data):
    peak = (0., '', 0)
    for name in expected._fields:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        ref = want.astype(float)
        scale = np.abs(ref)
        if name == 'qfrc_actuator':
            scale = np.abs(data.actuator_moment.astype(float) * expected.actuator_force[..., None]).sum(axis=1)
        elif name == 'unmet_force':
            scale = np.abs(data.requested_force.astype(float)) + np.abs(expected.actuator_force)
        ratio = np.abs(got - ref) / (BOUND * (1 + scale))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
        peak = max(peak, (float(ratio[index]), name, int(index[0])))
    assert actual.limited.dtype == np.bool_
    limited = expected.unmet_force != 0
    np.testing.assert_array_equal(actual.limited, limited)
    near = limited & (np.abs(expected.unmet_force) < BOUND)
    assert near.sum() <= 0.01 * limited.size
    fixed = (expected.energy == 0) | (expected.energy == data.capacity)
    np.testing.assert_array_equal(actual.energy[fixed], expected.energy[fixed])
    exact = ~limited | (expected.actuator_force == 0)
    np.testing.assert_array_equal(actual.actuator_force[exact], expected.actuator_force[exact])
    assert np.all((actual.energy >= 0) & (actual.energy <= data.capacity))
    assert np.all(actual.loss >= 0)


def _frame(case, nenv, step, history):
    from neuron_sim.actuation.drives.drive_energy_store import kernel as store

    env = np.arange(nenv)[:, None]
    moment = np.broadcast_to(np.array([[1, 0, 0], [0, 1, 0], [1, -1, 1], [0, 0, -1], [2, 1, 0]], np.float32),
                             (nenv, 5, 3))
    velocity = np.tile(np.array([2, -3, 1], np.float32), (nenv, 1))
    request = np.tile(np.array([4, 6, -2, -7, 3], np.float32), (nenv, 1))
    ids = np.tile(np.array([0, 0, 1, 1, 0], np.int32), (nenv, 1))
    valid = np.ones_like(ids, bool)
    bypass = np.zeros_like(valid)
    capacity = np.full_like(history, 2)
    reset = np.zeros_like(history, bool)
    reset_energy = np.full_like(history, 0.25)
    limits = (8, 6)
    if case in ('cycle', 'stale'):
        valid[:, 1:] = False
        velocity[:, 0] = (4, 4, -4, -4, 4)[step]
        request[:, 0] = 12
        limits = (100, 100)
    elif case == 'routing':
        rng = np.random.default_rng(181 + step)
        ids = rng.integers(0, 2, ids.shape, dtype=np.int32)
        valid = rng.random(ids.shape) > 0.2
        ids[~valid] = -1
        bypass = rng.random(ids.shape) < 0.2
        velocity = rng.integers(-4, 5, velocity.shape).astype(np.float32)
        request = rng.uniform(-5, 5, request.shape).astype(np.float32)
        capacity += ((env + step + [0, 1]) % 3) * 0.5
        reset = (env + [0, 1] + step) % 4 == 0
        limits = rng.uniform(1, 9, (2, nenv, 2)).astype(np.float32)
    elif case == 'reset':
        reset = (env + [0, 1] + step) % 3 == 0
        reset_energy[env[:, 0] % 2 == 0] = [0, 2]
        request *= (-1) ** step
        reset[-1, 0] = False
        valid[-1, [1, 4]] = False
        capacity[-1, 0] = (1, 0.5, 0.75)[step]
        limits = (16, 12)
        history = history.copy()
        history[reset] = np.nan
    elif case == 'off':
        reset[:, 0] = True
        reset_energy[:, 0] = capacity[:, 0] = 0
        velocity[:, 1] = 0
        bypass[:, 3] = True
        valid[:, 4] = False
        limits = (0, 5)
    elif case == 'exchange':
        bypass[:, 4] = True
        request[1::2] *= -1
        limits = ([13, 4], [6, 3])
    speed = (moment @ velocity[..., None])[..., 0]
    data = store.bind(moment, speed, request, ids, valid, history, capacity, *limits, 0.125,
                      charge_efficiency=[0.75, 0.83], discharge_efficiency=[0.8, 0.69],
                      bypass=bypass, reset=reset, reset_energy=reset_energy)
    return data, velocity


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,steps', [('cycle', 1, 5), ('exchange', 7, 1), ('off', 1, 1),
                                             ('routing', 129, 2), ('reset', 129, 3)])
def test_store(launch, case, nenv, steps):
    history = np.ones((nenv, 2), np.float32)
    reference = history.copy()
    for step in range(steps):
        data, velocity = _frame(case, nenv, step, history)
        expected = _reference(data, velocity, reference)
        before = data.energy.copy()
        actual = launch(data)
        np.testing.assert_array_equal(data.energy, before)
        _check(actual, expected, data)
        if case == 'cycle':
            assert actual.energy[0, 0] == (0, 0, 2, 2, 0)[step]
            if step in (1, 3):
                assert actual.actuator_force[0, 0] == actual.loss[0, 0] == 0
        if case == 'reset':
            assert actual.energy[-1, 0] == (0, 0.5, 0)[step]
        history, reference = actual.energy, expected.energy


@pytest.mark.simulator
def test_stale_history(launch):
    old = np.ones((1, 2), np.float32)
    first, velocity = _frame('stale', 1, 0, old)
    current = launch(first)
    expected = _reference(first, velocity, old)
    _check(current, expected, first)
    second, velocity = _frame('stale', 1, 1, current.energy)
    target = _reference(second, velocity, expected.energy)
    _check(launch(second), target, second)
    polluted = launch(second.replace(energy=old))
    assert polluted.actuator_force[0, 0] > target.actuator_force[0, 0] == 0
    with pytest.raises(AssertionError, match='actuator_force'):
        _check(polluted, target, second)


def _ledger(moment, qvel, command, slots, energy, capacity, charge_limit, discharge_limit, dt,
            charge_efficiency=1, discharge_efficiency=1, bypass=False, reset=False, reset_energy=0):
    nenv = len(qvel)
    shape = (nenv, len(slots))
    bypass = np.broadcast_to(bypass, command.shape)
    reset = np.broadcast_to(reset, shape)

    def groups(value):
        return np.broadcast_to(value, shape).astype(float)

    start = np.where(reset, groups(reset_energy), groups(energy))
    end = start.copy()
    charge, discharge, loss, external = (np.zeros(shape) for _ in range(4))
    terms = moment.astype(float) * qvel[:, None, :]
    speed = terms.sum(axis=2)
    force = np.zeros_like(speed)
    work = command.astype(float) * speed * dt
    eta_in, eta_out = map(groups, (charge_efficiency, discharge_efficiency))
    cap, max_in, max_out = map(groups, (capacity, charge_limit, discharge_limit))
    for env, group in np.ndindex(shape):
        index = env, group
        axes = [axis for axis in slots[group] if axis >= 0]
        coupled = [axis for axis in axes if not bypass[env, axis]]
        absorbed = sum(-min(work[env, axis], 0) for axis in coupled)
        delivered = sum(max(work[env, axis], 0) for axis in coupled)
        deposit = min(absorbed, max_in[index] * dt) * eta_in[index]
        withdrawal = min(delivered, max_out[index] * dt) / eta_out[index]
        exchange = min(deposit, withdrawal) if cap[index] else 0
        added = exchange + min(deposit - exchange, cap[index] - start[index])
        removed = exchange + min(withdrawal - exchange, start[index])
        end[index] += added - removed
        received = added / eta_in[index]
        sent = removed * eta_out[index]
        charge[index], discharge[index] = received / dt, sent / dt
        loss[index] = (received - added) + (removed - sent)
        for axis in axes:
            key = env, axis
            force[key] = command[key]
            if bypass[key]:
                external[index] += work[key]
            elif work[key] < 0:
                force[key] *= received / absorbed
            elif work[key] > 0:
                force[key] *= sent / delivered
    return speed, force, charge, discharge, start, end, loss, external


def _reference_check(moment, qvel, command, slots, energy, capacity, charge_limit, discharge_limit, dt, **options):
    dtype = qvel.dtype
    dt = float(dtype.type(dt))
    args = moment, qvel, command, slots, energy, capacity, charge_limit, discharge_limit, dt
    inputs = [value for value in (*args, *options.values()) if isinstance(value, np.ndarray)]
    before = [value.copy() for value in inputs]
    result = drive_energy_store.run(*args, **options)
    for value, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(value, original)
    speed, force, charge, discharge, start, end, loss, external = _ledger(*args, **options)
    ratios = []

    def compare(actual, expected, scale=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        if scale is None:
            scale = np.abs(expected)
        bound = 16 * np.finfo(dtype).eps * (scale + 1)
        ratio = np.abs(actual.astype(float) - expected) / bound
        ratios.append(ratio.max(initial=0))
        assert ratios[-1] <= 1, (ratios[-1], np.unravel_index(ratio.argmax(), ratio.shape))

    load_terms = moment * force[..., None]
    compare(result.actuator_velocity, speed, np.abs(moment.astype(float) * qvel[:, None, :]).sum(axis=2))
    compare(result.actuator_force, force)
    compare(result.unmet_force, command - force, np.abs(command.astype(float)) + np.abs(force))
    compare(result.qfrc_actuator, load_terms.sum(axis=1), np.abs(load_terms).sum(axis=1))
    compare(result.shaft_power, speed * force)
    compare(result.charge_power, charge)
    compare(result.discharge_power, discharge)
    compare(result.energy, end)
    compare(result.loss, loss)
    compare(result.bypass_work, external)
    assert np.all((result.energy >= 0) & (result.energy <= capacity))
    assert np.all(result.loss >= 0)
    np.testing.assert_array_equal(result.shaft_power, result.actuator_velocity * result.actuator_force)
    np.testing.assert_array_equal(result.unmet_force, command - result.actuator_force)
    np.testing.assert_array_equal(result.actuator_force[force == 0], 0)
    np.testing.assert_array_equal(result.energy[charge + discharge == 0], start[charge + discharge == 0])
    mechanical = (result.qfrc_actuator * qvel).sum(axis=1) * dt
    terms = np.abs(load_terms * qvel[:, None, :]).sum(axis=(1, 2)) * dt
    compare(mechanical, (force * speed).sum(axis=1) * dt, terms)
    for group, row in enumerate(slots):
        axes = row[row >= 0]
        actual_work = result.shaft_power[:, axes].sum(axis=1) * dt
        change = result.energy[:, group] - start[:, group].astype(dtype)
        residual = actual_work + change + result.loss[:, group] - result.bypass_work[:, group]
        scale = (np.abs(force[:, axes] * speed[:, axes]).sum(axis=1) * dt
                 + (start + end + loss + np.abs(external))[:, group])
        compare(residual, np.zeros(len(qvel)), scale)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed,initial,expected,final', [
    (-2, 0, 4, 1), (-2, 0.75, 1, 1), (-2, 1, 0, 1),
    (2, 1, 1, 0), (2, 0.5, 0.5, 0), (2, 0, 0, 0), (0, 0, 8, 0),
])
def test_reverse_and_bounds(dtype, speed, initial, expected, final):
    result = _reference_check(np.ones((1, 1, 1), dtype), np.array([[speed]], dtype), np.array([[8]], dtype),
                              np.array([[0]]), initial, 1, 8, 2, 0.25, charge_efficiency=0.5,
                              discharge_efficiency=0.5)
    np.testing.assert_array_equal(result.actuator_force, [[expected]])
    np.testing.assert_array_equal(result.energy, [[final]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('capacity,initial,limits,expected', [
    (4, 0, (8, 12), [-2, -6, 0.5, 1.5]),
    (4, 4, (16, 2), [-2, -6, 0.5, 1.5]),
    (4, 2, (4, 4), [-1, -3, 1, 3]),
    (4, 2, (0, 0), [0, 0, 0, 0]),
    (0, 0, (16, 16), [0, 0, 0, 0]),
])
def test_shared_exchange(dtype, capacity, initial, limits, expected):
    moment = np.array([[[1], [1], [1], [1], [-2], [0], [3]]], dtype)
    command = np.array([[-4, -12, 4, 12, 5, -7, 11]], dtype)
    result = _reference_check(moment, np.ones((1, 1), dtype), command, np.array([[3, 0, 2, 4, 5, 1]]),
                              initial, capacity, *limits, 0.25, charge_efficiency=0.5, discharge_efficiency=0.5,
                              bypass=np.arange(7) == 4)
    np.testing.assert_array_equal(result.actuator_force, [[*expected, 5, -7, 0]])
    np.testing.assert_array_equal(result.bypass_work, [[-2.5]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cycle_no_residual_work(dtype):
    energy = np.array([[0.9]], dtype)
    axis = np.ones((1, 1), dtype)
    for speed, endpoint, blocked in [(3, 0, False), (3, 0, True), (-3, 1, False), (-3, 1, True), (3, 0, False)]:
        result = _reference_check(axis[:, :, None], axis * speed, axis * 7, np.array([[0]]), energy, 1, 100, 100,
                                  0.1, charge_efficiency=dtype(0.71), discharge_efficiency=dtype(0.83))
        np.testing.assert_array_equal(result.energy, [[endpoint]])
        if blocked:
            np.testing.assert_array_equal(result.actuator_force, 0)
            np.testing.assert_array_equal(result.loss, 0)
        energy = result.energy


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_multistep_local_reset(dtype, nenv):
    rng = np.random.default_rng(81)
    slots = np.array([[3, 1, -1], [2, 4, 0], [-1, -1, -1]])
    moment = rng.integers(-2, 3, (nenv, 5, 3)).astype(dtype)
    energy = rng.uniform(0, 1, (nenv, 3)).astype(dtype)
    capacity = np.array([1, 2, 3], dtype)
    eta = np.array([0.83, 0.69, 1], dtype)
    for step in range(6):
        qvel = rng.integers(-4, 5, (nenv, 3)).astype(dtype) / 2
        command = rng.uniform(-5, 5, (nenv, 5)).astype(dtype)
        reset = (np.arange(nenv)[:, None] + np.arange(3) + step) % 5 == 2
        limits = rng.uniform(1, 9, (2, nenv, 3)).astype(dtype)
        result = _reference_check(moment, qvel, command, slots, energy, capacity, *limits, 0.125,
                                  charge_efficiency=eta, discharge_efficiency=eta[::-1],
                                  reset=reset, reset_energy=capacity / 2, bypass=rng.random(command.shape) < 0.2)
        assert not np.shares_memory(result.energy, energy)
        energy = result.energy


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('options', [dict(energy=-1), dict(energy=3), dict(dt=0), dict(charge_limit=-1),
                                     dict(discharge_efficiency=0), dict(charge_efficiency=1.1),
                                     dict(group_slots=[[0, 0]]), dict(group_slots=[[1]]), dict(reset=1)])
def test_invalid_configuration(dtype, options):
    params = dict(group_slots=[[0]], energy=1, capacity=2, charge_limit=2, discharge_limit=3, dt=1)
    params.update(options)
    with pytest.raises(ValueError):
        drive_energy_store.run(np.ones((1, 1, 1), dtype), np.ones((1, 1), dtype), np.ones((1, 1), dtype), **params)
