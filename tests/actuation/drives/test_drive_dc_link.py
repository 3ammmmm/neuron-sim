"""Compare complete DC link ledgers on the two CPU execution paths, and check closed-form trajectories and
independent charge and work ledgers of the reference."""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_dc_link import reference as numpy_ref
from neuron_sim.actuation.drives.drive_dc_link import reference as drive_dc_link
from tests.support import compiled as compiled_support


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_dc_link import kernel as drive_dc_link

    if request.param == 'nki':
        def simulate(*args, connected):
            with _testing.simulator_only():
                return drive_dc_link.run(*args, connected=connected)

        return simulate

    compiler = compiled_support.fresh()
    kernels = {}
    launches = count()

    def compiled(voltage, cap, limit, ids, supply, drive, regen, dt, *, connected):
        nenv, groups = voltage.shape
        branches = supply.shape[1]
        key = groups, branches
        if key not in kernels:
            kernels[key] = drive_dc_link.build(groups=groups, branches=branches)
        kernel = kernels[key]
        assert kernel.sbuf_peak <= _conv.CAPACITY
        assert kernel.writes == numpy_ref.DCLinkResult._fields
        data = SimpleNamespace(nenv=nenv, voltage=voltage, capacitance=np.broadcast_to(cap, voltage.shape),
                               voltage_limit=np.broadcast_to(limit, voltage.shape),
                               group_id=np.broadcast_to(ids, supply.shape),
                               connected=np.broadcast_to(connected, supply.shape),
                               supply_current=supply, drive_current=drive, regen_current=regen,
                               timestep=np.full(nenv, dt, np.float32))
        chunks = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            chunks.append(outputs)
        return drive_dc_link.DCLinkResult(*(np.concatenate(parts)[:nenv, 0, :, 0]
                                            for parts in zip(*chunks, strict=True)))

    return compiled


def _check(execute, voltage, cap, limit, ids, supply, drive, regen, dt, connected=True, *, reference=None):
    actual = execute(voltage, cap, limit, ids, supply, drive, regen, dt, connected=connected)
    start = voltage if reference is None else reference
    wiring = np.broadcast_to(ids, drive.shape)
    enabled = np.broadcast_to(connected, drive.shape)
    rows = []
    for env, groups in enumerate(wiring):
        row = slice(env, env + 1)
        valid_ids = np.where((groups >= 0) & (groups < voltage.shape[1]), groups, -1)
        rows.append(numpy_ref.run(start[row], np.broadcast_to(cap, start.shape)[row],
                                  np.broadcast_to(limit, start.shape)[row], valid_ids,
                                  supply[row], drive[row], regen[row], dt, connected=enabled[row]))
    expected = numpy_ref.DCLinkResult(*(np.concatenate(parts) for parts in zip(*rows, strict=True)))
    assert actual._fields == expected._fields
    worst = 0.
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all(), name
        error = np.abs(got.astype(float) - want)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(want.astype(float)) + 1)
        ratio = np.max(error / bound)
        assert ratio <= 1, (name, ratio, got, want)
        worst = max(worst, ratio)
        fixed = want == 0
        if name == 'voltage':
            fixed |= (want == limit) | (expected.capacitor_current == 0)
        np.testing.assert_array_equal(got[fixed].view(np.uint32), want[fixed].view(np.uint32), err_msg=name)
    return actual, expected


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dynamic_routing(execute, nenv):
    rng = np.random.default_rng(139 + nenv)
    limit = rng.uniform(4, 9, (nenv, 3)).astype(np.float32)
    voltage = limit * rng.random(limit.shape, dtype=np.float32)
    cap = rng.uniform(.4, 2, voltage.shape).astype(np.float32)
    ids = rng.integers(-1, 3, (nenv, 5), dtype=np.int32)
    channels = rng.uniform(0, 6, (3, nenv, 5)).astype(np.float32)
    connected = rng.random(ids.shape) > .15
    _check(execute, voltage, cap, limit, ids, *channels, .17, connected)


@pytest.mark.simulator
def test_regen_only(execute):
    voltage = np.array([[2]], np.float32)
    zero = np.zeros_like(voltage)
    result, _ = _check(execute, voltage, 2, 10, [0], zero, zero, voltage, .5)
    assert result.voltage.item() == 2.5
    assert result.regen_work.item() == result.energy_change.item() == 2.25


@pytest.mark.simulator
def test_shunt_and_shortage(execute):
    voltage = np.array([[4, 1], [5, 0]], np.float32)
    channels = np.array([[[3, 1, 0]], [[1, 2, 6]], [[4, 0, 1]]], np.float32).repeat(2, axis=1)
    result, _ = _check(execute, voltage, 2, 5, [0, 1, 1], *channels, 1)
    np.testing.assert_array_equal(result.shunt_work[:, 0], [18, 30])
    np.testing.assert_array_equal(result.drive_current, [[1, 1, 3], [1, .5, 1.5]])


@pytest.mark.simulator
def test_open_branches(execute):
    voltage = np.array([[2, 0, 5], [3, 4, 1]], np.float32)
    ids = np.array([[0, 1, -1, 3, -2], [2, 0, 1, -1, 2147483647]], np.int32)
    connected = np.array([[True, False, True, True, True], [False, False, False, True, True]])
    channel = np.array([[1, np.nan, np.inf, -np.inf, np.nan], [np.nan] * 5], np.float32)
    result, _ = _check(execute, voltage, 1, 5, ids, channel, channel, channel, .25, connected)
    np.testing.assert_array_equal(result.voltage, [[2.25, 0, 5], [3, 4, 1]])


@pytest.mark.simulator
def test_rewire_and_commit(execute):
    voltage = reference = np.array([[3, 4, 2], [2, 3, 4]], np.float32)
    ids = np.array([[0, 1, 0, 1, -1], [2, 1, 1, 2, 0]], np.int32)
    currents = np.array([[2, 4, 3, 1, 5], [1, 2, 3, 4, 5]], np.float32)
    zero = np.zeros_like(currents)
    for step, channels in enumerate(((currents, zero, currents), (zero, currents, zero),
                                     (zero, 3 * currents, zero), (zero, zero, currents))):
        result, expected = _check(execute, voltage, [1, 2, .5], 6, np.roll(ids, step, axis=1),
                                  *channels, .5, reference=reference)
        voltage, reference = result.voltage, expected.voltage


def _reference_check(voltage, cap, limit, groups, supply, drive, regen, dt, connected=True):
    dtype = voltage.dtype
    args = voltage, cap, limit, groups, supply, drive, regen, dt
    originals = [np.copy(value) for value in (*args, connected)]
    result = drive_dc_link.run(*args, connected=connected)
    for value, original in zip((*args, connected), originals, strict=True):
        np.testing.assert_array_equal(value, original)
    assert not np.shares_memory(result.voltage, voltage)
    dt = float(dtype.type(dt))
    cap, limit = (np.broadcast_to(np.asarray(value, dtype), voltage.shape).astype(float) for value in (cap, limit))
    active = np.broadcast_to(connected, supply.shape) & (np.asarray(groups) >= 0)
    channels = [np.where(active, value, 0).astype(float) for value in (supply, drive, regen)]
    works = [np.zeros(supply.shape) for _ in channels]
    actual_channels = result.supply_current, result.drive_current, result.regen_current
    actual_works = result.supply_work, result.drive_work, result.regen_work
    for field in (*actual_channels, *actual_works):
        assert np.all(field[~active] == 0)
    end, charge, energy, change, stored, diverted, heat = (np.zeros(voltage.shape) for _ in range(7))
    ratios = []

    def check(actual, expected, scale=None):
        if scale is None:
            scale = np.abs(expected)
        ratio = np.abs(np.asarray(actual, float) - expected) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert np.all(ratio <= 1), (actual, expected, ratio)
        ratios.append(np.max(ratio, initial=0))

    for env, group in np.ndindex(voltage.shape):
        key = env, group
        ids = [branch for branch, link in enumerate(groups) if link == group]
        start = float(voltage[key])
        initial = cap[key] * start
        added, drawn, returned = [sum(channel[env, ids]) * dt for channel in channels]
        available = initial + added + returned
        if drawn > available:
            channels[1][env, ids] *= available / drawn
        excess = max(0, available - drawn - cap[key] * limit[key])
        charge[key] = max(0, available - drawn - excess)
        end[key] = charge[key] / cap[key]
        energy[key] = charge[key] ** 2 / (2 * cap[key])
        change[key] = energy[key] - initial ** 2 / (2 * cap[key])
        stored[key] = (charge[key] - initial) / dt
        diverted[key] = excess / dt
        average = (start + end[key]) / 2
        heat[key] = excess * average
        for work, channel in zip(works, channels, strict=True):
            work[env, ids] = channel[env, ids] * dt * average
        actual_in, actual_out, actual_return = [sum(channel[env, ids].astype(float)) for channel in actual_channels]
        net = actual_in + actual_return - actual_out - float(result.shunt_current[key])
        check(result.charge[key], initial + dt * net,
              initial + added + returned + min(drawn, available) + excess)
        supplied, used, recovered = [sum(work[env, ids].astype(float)) for work in actual_works]
        balance = supplied + recovered - used - float(result.shunt_work[key])
        throughput = sum(sum(work[env, ids]) for work in works) + heat[key]
        check(balance, change[key], throughput + abs(change[key]))
        check(balance, float(result.energy[key]) - initial * start / 2,
              throughput + energy[key] + initial * start / 2)
        if not active[env, ids].any():
            assert result.voltage[key] == start
            assert result.energy_change[key] == result.shunt_current[key] == result.capacitor_current[key] == 0
        if available <= drawn or excess > 0:
            assert result.voltage[key] == (0 if available <= drawn else limit[key])

    expected = (*channels, stored, diverted, charge, end, energy, change, *works, heat)
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        check(actual, reference)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('currents', [(3, 0, 0), (0, 2, 0), (0, 0, 4), (3, 5, 2)])
def test_constant_current(dtype, currents):
    voltage = np.array([[6, 6]], dtype)
    cap = np.array([0.5, 2], dtype)
    supply, drive, regen = (np.full((1, 2), value, dtype) for value in currents)
    for step in range(1, 5):
        result = _reference_check(voltage, cap, 12, [1, 0], supply, drive, regen, 0.125)
        voltage = result.voltage
        elapsed = step / 8
        net = currents[0] + currents[2] - currents[1]
        np.testing.assert_array_equal(voltage, [6 + elapsed * net / cap])
        np.testing.assert_array_equal(result.charge, [6 * cap + elapsed * net])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_crossed_groups(dtype):
    voltage = np.array([[3, 8, 2]], dtype)
    supply, drive, regen = np.array([[[2, 1, 0, 99]], [[0, 4, 1, 99]], [[4, 0, 1, 99]]], dtype)
    result = _reference_check(voltage, [1, 2, 3], 10, [1, 0, 1, -1], supply, drive, regen, 0.5)
    np.testing.assert_array_equal(result.voltage, [[1.5, 9.5, 2]])
    np.testing.assert_array_equal(result.capacitor_current, [[-3, 6, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shunt_and_empty_link(dtype):
    voltage = np.array([[4, 1], [5, 0]], dtype)
    supply = np.array([[3, 1, 0], [3, 1, 0]], dtype)
    regen = np.array([[4, 0, 1], [4, 0, 1]], dtype)
    drive = np.array([[1, 2, 6], [1, 2, 6]], dtype)
    result = _reference_check(voltage, [2, 2], 5, [0, 1, 1], supply, drive, regen, 1)
    np.testing.assert_array_equal(result.shunt_work, [[18, 0], [30, 0]])
    np.testing.assert_array_equal(result.drive_current, [[1, 1, 3], [1, 0.5, 1.5]])
    np.testing.assert_array_equal(result.energy_change, [[9, -1], [0, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [7, 129])
def test_four_steps(dtype, nenv):
    rng = np.random.default_rng(39)
    groups = np.array([2, 0, 2, 1, 0, -1, 1, 2])
    cap = np.array([0.5, 1.25, 0.75, 1.7], dtype)
    limit = np.array([5, 4, 6, 7], dtype)
    voltage = rng.uniform(1, 3, (nenv, 4)).astype(dtype)
    for direction in (1, -1, 1, -1):
        supply, drive, regen = rng.uniform(0.2, 1.2, (3, nenv, len(groups))).astype(dtype)
        if direction > 0:
            regen *= 5
        else:
            drive *= 9
        connected = rng.random(supply.shape) > 0.2
        connected[0] = False
        connected[-1] = True
        supply[~connected] = np.nan
        result = _reference_check(voltage, cap, limit, groups, supply, drive, regen, 0.5, connected)
        assert np.all(result.energy_change[-1, :3] * direction > 0)
        voltage = result.voltage


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_branches(dtype):
    empty = np.empty((1, 0), dtype)
    _reference_check(np.array([[3.25, 0]], dtype), 0.3, 4, np.array([], int), empty, empty, empty, 0.25)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('groups', [[-2], [1], [0.5], [[0]]])
def test_invalid_group(dtype, groups):
    value = np.ones((1, 1), dtype)
    with pytest.raises(ValueError, match='group'):
        drive_dc_link.run(value, 1, 2, groups, value, value, value, 1)
