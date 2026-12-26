"""Event-log replay and independent actuator-space implicit feedback equations, then complete feedback
trajectories compared on NKI and compiled trn2 programs."""

from pathlib import Path

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_async_measurement.reference import Samples, step
from neuron_sim.actuation.pd.pd_async_measurement import reference as numpy_ref


def _single(dtype, position, velocity=None, now=4, state=None, **options):
    if velocity is None:
        velocity = Samples(np.zeros((1, 1, 1, 1), dtype), now)
    return step(np.ones((1, 1, 1), dtype), position, velocity, now, 1, 0, 2, 1, 3, 0.5,
                state=state, **options)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_future_not_queued(dtype):
    samples = Samples([[[[2, 999]]]], [3, 5], [1, 100])
    first = _single(dtype, samples)
    assert first.qpos.item() == 2
    assert first.state[0].time.item() == 3
    later = _single(dtype, samples._replace(valid=False), now=6, state=first.state)
    assert later.qpos.item() == 2


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_one_vote_per_source(dtype):
    samples = Samples([[[[5, 99, 8], [1, 2, 3]]]], [[4, 4, 2], [3, 1, 0]], [[3, 20, 7], [1, 8, 9]])
    first = _single(dtype, samples)
    assert first.qpos.item() == 4
    replay = _single(dtype, samples._replace(value=np.full((1, 1, 2, 3), -5)), state=first.state)
    assert replay.qpos.item() == 4
    np.testing.assert_array_equal(replay.state[0].time, [[[4, 3]]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('bad', [dict(value=[[[[np.nan]]]]), dict(time=np.nan), dict(time=np.inf),
                                 dict(confidence=0), dict(confidence=-1), dict(confidence=np.inf), dict(valid=False)])
def test_invalid_packet_does_not_replace_history(dtype, bad):
    samples = Samples([[[[7]]]], 3, max_age=2)
    first = _single(dtype, samples)
    invalid = Samples([[[[99]]]], 5, max_age=2)._replace(**bad)
    held = _single(dtype, invalid, now=5, state=first.state)
    assert held.qpos.item() == 7
    expired = _single(dtype, invalid, now=6, state=held.state, force_min=2)
    assert not expired.qpos_valid.item() and expired.qvel_valid.item()
    assert expired.qpos.item() == expired.actuator_force.item() == 0
    assert expired.state[0].time.item() == 3
    assert expired.qacc.item() == 3


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_outage_and_recovery(dtype):
    samples = Samples([[[[2], [8]]]], 4, max_age=[1, 2])
    first = _single(dtype, samples)
    outage = samples._replace(available=[False, True], valid=False)
    assert _single(dtype, outage, state=first.state).qpos.item() == 8
    stale = _single(dtype, samples._replace(time=5), now=8, state=first.state)
    assert not stale.qpos_valid.item()
    np.testing.assert_array_equal(stale.state[0].time, 4)
    fresh = _single(dtype, samples._replace(time=8, available=[True, False]), now=8, state=stale.state)
    assert fresh.qpos.item() == 2
    np.testing.assert_array_equal(fresh.state[0].time, [[[8, 4]]])
    np.testing.assert_array_equal(stale.state[0].time, 4)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_no_packets(dtype):
    empty = Samples(np.empty((1, 1, 2, 0), dtype), [])
    result = _single(dtype, empty, empty, force_max=-1)
    for field in result[:6]:
        np.testing.assert_array_equal(field, 0)
    for stream in result.state:
        np.testing.assert_array_equal(stream.time, -np.inf)
        np.testing.assert_array_equal(stream.confidence, 0)
    assert result.qacc.item() == 3


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_environment_history_isolation(dtype):
    rows = np.arange(129, dtype=dtype)
    mass = np.ones((129, 1, 1), dtype)
    stamps = rows[:, None, None, None] / 2
    position = Samples(stamps + 1, stamps, max_age=1)
    velocity = Samples(-stamps, stamps, max_age=1)
    first = step(mass, position, velocity, rows / 2, 0, 0, 1, 1, 0, 0.25)
    later = step(mass, position._replace(valid=False), velocity._replace(valid=False),
                 rows / 2 + 1, 0, 0, 1, 1, 0, 0.25, state=first.state)
    np.testing.assert_array_equal(later.qpos[:, 0], rows / 2 + 1)
    np.testing.assert_array_equal(later.qvel[:, 0], -rows / 2)
    for previous, current in zip(first.state, later.state, strict=True):
        for old, new in zip(previous, current, strict=True):
            assert not np.shares_memory(old, new)
            np.testing.assert_array_equal(old, new)


def _replay(samples, now, logs):
    shape = samples.value.shape[:-1]
    fused = np.zeros(shape[:2])
    present = np.zeros(shape[:2], bool)
    last = np.zeros(shape), np.full(shape, -np.inf), np.zeros(shape)
    for row, axis in np.ndindex(shape[:2]):
        votes = []
        for source in range(shape[-1]):
            key = row, axis, source
            log = logs.setdefault(key, {})
            cutoff = float(now[row]) - float(samples.max_age[source])
            online = samples.available[key]
            for packet in range(samples.value.shape[-1]):
                index = (*key, packet)
                stamp = float(samples.time[index])
                if online and samples.valid[index] and cutoff <= stamp <= now[row]:
                    log.setdefault(stamp, (float(samples.value[index]), float(samples.confidence[index])))
            if log:
                latest = max(log)
                value, weight = log[latest]
                last[0][key], last[1][key], last[2][key] = value, latest, weight
                if online and latest >= cutoff:
                    votes.append((value, weight))
        if votes:
            present[row, axis] = True
            readings, weights = zip(*votes, strict=True)
            fused[row, axis] = np.average(readings, weights=weights)
    return fused, present, last


def _forces(mass, position, velocity, active, dt, load, kp, kd, target, speed, lower, upper):
    response = np.linalg.inv(mass.astype(np.float64))
    free_speed = velocity + dt * (response @ load)
    error = kp * (target - (position + dt * free_speed)) + kd * (speed - free_speed)
    system = np.eye(len(active)) + np.diag(active * (dt * kd + dt**2 * kp)) @ response
    raw = np.linalg.solve(system, active * error)
    submitted = np.where(active, np.clip(raw, lower, upper), 0)
    return raw, submitted, response @ (submitted + load)


def _stream(rng, now, frame, sources, packets, period):
    shape = len(now), 2, sources, packets
    offsets = rng.integers(-2, 7, shape) / 4
    valid = (rng.random(shape) > 0.2) & (frame % period == 0)
    return Samples(rng.uniform(-1, 1, shape).astype(now.dtype),
                   now[:, None, None, None] - offsets.astype(now.dtype),
                   rng.uniform(0.25, 2, shape).astype(now.dtype), valid,
                   np.arange(1, sources + 1, dtype=now.dtype) / 2,
                   rng.random(shape[:-1]) > 0.15)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('rates', [(1, 3), (2, 1)])
def test_multirate_history(dtype, nenv, rates):
    rng = np.random.default_rng(68)
    mass = np.tile(np.array([[2, 0.5], [0.5, 3]], dtype), (nenv, 1, 1))
    dt = rng.integers(1, 4, nenv).astype(dtype) / 16
    load = rng.uniform(-1, 1, (nenv, 2)).astype(dtype)
    enabled = rng.random((nenv, 2)) > 0.1
    kp, kd, target, speed, lower, upper = np.array([[3, 2], [1, 1.5], [0.5, -0.5],
                                                  [-0.25, 0.25], [-2, -1], [1, 2]], dtype)
    logs = {}, {}
    state = None
    peak = 0
    for frame in range(9):
        now = np.arange(nenv, dtype=dtype) / 8 + frame / 2
        position = _stream(rng, now, frame, 3, 4, rates[0])
        velocity = _stream(rng, now, frame, 2, 2, rates[1])
        result = step(mass, position, velocity, now, target, speed, kp, kd, load, dt, lower, upper, enabled,
                      state=state)
        state = result.state
        pos, pos_ok, pos_last = _replay(position, now, logs[0])
        vel, vel_ok, vel_last = _replay(velocity, now, logs[1])
        for actual, expected in zip((*state[0], *state[1]), (*pos_last, *vel_last), strict=True):
            assert actual.dtype == dtype
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(result.qpos_valid, pos_ok, strict=True)
        np.testing.assert_array_equal(result.qvel_valid, vel_ok, strict=True)
        active = enabled & pos_ok & vel_ok
        forces = [_forces(mass[row], pos[row], vel[row], active[row], float(dt[row]), load[row],
                          kp, kd, target, speed, lower, upper) for row in range(nenv)]
        raw, force, acc = np.stack(forces, axis=1)
        for actual, expected in zip((*result[:2], *result[4:7]), (pos, vel, raw, force, acc), strict=True):
            assert actual.dtype == dtype and actual.shape == expected.shape
            ratio = np.abs(actual - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
            peak = max(peak, ratio.max())
            assert np.all(ratio <= 1)
            if dtype == np.float64:
                assert np.all(ratio <= np.finfo(np.float64).eps / np.finfo(np.float32).eps)
        for actual, expected in ((result.unlimited_force, raw), (result.actuator_force, force)):
            testing.assert_fields({'actuator_force': actual}, {'actuator_force': expected}, 'actuation', dtype=dtype)
        testing.assert_fields({'qacc_smooth': result.qacc}, {'qacc_smooth': acc}, 'solve_m', dtype=dtype)
        fixed = ~active | (raw <= lower) | (raw >= upper)
        np.testing.assert_array_equal(result.actuator_force[fixed], force[fixed])
        np.testing.assert_array_equal(result.qpos[~pos_ok], 0)
        np.testing.assert_array_equal(result.qvel[~vel_ok], 0)


def _compiled(model, data, folder):
    from neuron_sim.actuation.pd.pd_async_measurement import kernel as device

    from tests.support import compiled

    kernel = device.build(model)
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            if host.dtype == bool:
                assert tile.dtype == np.int32 and np.isin(tile, [0, 1]).all()
            else:
                assert tile.dtype == np.float32
            chunks[name].append(tile.reshape(128, *host.shape[1:]).astype(host.dtype))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def _check(actual, expected, options):
    for got, ref in zip(actual.state, expected.state, strict=True):
        for field, target in zip(got, ref, strict=True):
            np.testing.assert_array_equal(field.view(np.uint32), target.view(np.uint32), strict=True)
    worst = 0.
    for name in expected._fields[:-1]:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if ref.dtype == bool:
            np.testing.assert_array_equal(got, ref)
            continue
        assert np.isfinite(got).all()
        ratio = abs(got.astype(np.float64) - ref) / ((1 + abs(ref.astype(np.float64))) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, (name, ratio.max())
        worst = max(worst, ratio.max())
    disabled = ~(expected.qpos_valid & expected.qvel_valid & options.get('enabled', True))
    clipped = expected.actuator_force != expected.unlimited_force
    fixed = disabled | clipped
    np.testing.assert_array_equal(actual.actuator_force[fixed], expected.actuator_force[fixed])
    np.testing.assert_array_equal(actual.unlimited_force[disabled], 0.)
    for channel in ('qpos', 'qvel'):
        np.testing.assert_array_equal(getattr(actual, channel)[~getattr(expected, channel + '_valid')], 0.)


def _frames(case, nenv):
    rows = np.arange(nenv, dtype=np.float32)
    now = 4 + rows / 8
    rng = np.random.default_rng(417 + nenv)
    axes = 1 if case in ('future', 'empty') else 3
    shape = nenv, axes
    mass = np.broadcast_to(np.eye(axes, dtype=np.float32) * 2 + .25, (*shape, axes)).copy()
    mass[:, 0, 0] += rows / 128
    target, speed, load = rng.uniform(-1, 1, (3, *shape)).astype(np.float32)
    controls = target, speed, 3., 1.25, load, .125 + rows / 2048
    options = dict(force_min=-.75, force_max=.5, enabled=(rows[:, None] + np.arange(axes)) % 5 != 2)
    stamp = now[:, None, None, None]
    values = rng.uniform(-2, 2, (*shape, 2, 4)).astype(np.float32)
    position = numpy_ref.Samples(values, stamp + [-1, 0, -2, 1], [1., 2., 3., 4.], max_age=[1., 2.])
    velocity = numpy_ref.Samples(rng.uniform(-1, 1, (*shape, 3, 2)).astype(np.float32), stamp + [0, -1],
                                 [[[1.], [2.], [4.]]], max_age=2.)
    if case == 'future':
        position = numpy_ref.Samples([[[[2., 999.]]]], [3., 5.], [1., 100.])
        options = {}
    elif case == 'empty':
        position = velocity = numpy_ref.Samples(np.empty((*shape, 2, 0), np.float32), [])
        options = dict(force_min=2.)
    elif case == 'duplicate':
        position = position._replace(time=stamp + [0, -1, 0, -2], confidence=[[1, 2, 100, 3], [3, 1, 90, 4]])
    elif case == 'invalid':
        values[:, 0, 0, 1] = np.nan
        values[:, 1, 1, 1] = np.inf
        position = position._replace(confidence=[[1, 2, -1, 3], [1, 2, np.inf, 0]])
        velocity = velocity._replace(time=stamp + [[np.nan, -1], [0, -2], [np.inf, -3]],
                                     confidence=[[1, 0], [np.inf, 2], [3, 1]])
    elif case == 'dynamic':
        position = position._replace(time=4 + (rows // 4 * .5)[:, None, None, None] + [.25, 0, .125, .375])
        velocity = velocity._replace(valid=(rows[:, None, None, None] % 3 != 1) | np.array([False, True]))
    yield (mass, position, velocity, now, *controls), options
    if case in ('future', 'dynamic', 'duplicate'):
        replay = position._replace(valid=False) if case != 'duplicate' else position._replace(value=-values)
        yield (mass, replay, velocity._replace(valid=False), now + 1, *controls), options
    if case == 'recovery':
        outage = position._replace(available=False, time=stamp + 1, value=-values)
        yield (mass, outage, velocity._replace(valid=False), now + 1, *controls), options
        fresh = position._replace(time=stamp + [1, 3, 2, 4], available=[False, True])
        yield (mass, fresh, velocity._replace(time=stamp + [3, 2]), now + 3, *controls), options
    if case == 'invalid':
        yield (mass, position._replace(valid=False), velocity._replace(valid=False), now + 3, *controls), options


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('future', 1), ('dynamic', 129), ('duplicate', 7), ('invalid', 7),
                                       ('empty', 1), ('recovery', 7)])
def test_feedback(level, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.pd_async_measurement import kernel as device

    previous = reference = None
    for index, (args, options) in enumerate(_frames(case, nenv)):
        expected = numpy_ref.step(*args, **options, state=reference)
        model, data = device.prepare(*args, **options, state=previous)
        if level == 'nki':
            output, info = _conv.run_segment(model, data, device.BINDING.segment)
            assert info['executed'] == 'simulator'
        else:
            output = _compiled(model, data, tmp_path / str(index))
        actual = device.result(output)
        _check(actual, expected, options)
        previous, reference = actual.state, expected.state
