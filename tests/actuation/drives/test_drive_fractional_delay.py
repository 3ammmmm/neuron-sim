"""Independent frame chains for the two CPU validation levels, and chronological control lists and independent
scalar drive trajectories of the reference."""

import math
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pytest
expm = pytest.importorskip("scipy.linalg").expm

from neuron_sim.actuation.drives.drive_fractional_delay import reference as numpy_ref  # noqa: E402
from neuron_sim.actuation.drives.drive_fractional_delay.reference import History, run  # noqa: E402


def _launch(level, kernel, data, folder):
    if level == 'nki':
        result = kernel.simulate(data)
        return tuple(getattr(result, name) for name in kernel.writes)

    from tests.support import compiled

    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        for name, tile in zip(kernel.writes, outputs, strict=True):
            assert tile.dtype == getattr(data, name).dtype
            assert tile.shape[:2] == (128, kernel.G)
        batches.append(outputs)
    return tuple(np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
                 for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True))


def _exact(got, ref):
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


def _check(actual, ref, previous, inputs):
    from neuron_sim.actuation.drives.drive_fractional_delay import kernel as drive

    expected = (*ref.history, *ref[1:])
    moment = np.where(inputs['enabled'][..., None], inputs['actuator_moment'], 0).astype(float)
    scale = abs(moment * ref.actuator_force[..., None]).sum(axis=1)
    for name, got, target in zip(drive.BINDING.writes, actual, expected, strict=True):
        assert got.shape == target.shape
        if name in ('cursor', 'length'):
            assert got.dtype == np.int32
            np.testing.assert_array_equal(got, target)
            continue
        assert got.dtype == target.dtype == np.float32
        if name.startswith('history_'):
            _exact(got, target)
            continue
        magnitude = scale if name == 'qfrc_actuator' else abs(target.astype(float))
        error = abs(got.astype(float) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + magnitude))
        assert np.all(ratio <= 1), (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
    same = numpy_ref.run(history=previous[0], act=previous[1], act_dot=previous[2], **inputs)
    disabled = ~inputs['enabled']
    for got, target in zip(actual[5:8], same[2:5], strict=True):
        _exact(got[disabled], target[disabled])
    lower, upper = inputs['actrange'].T
    endpoint = (ref.act == lower) | (ref.act == upper)
    _exact(actual[5][endpoint], ref.act[endpoint])
    stopped = (endpoint & (ref.act_dot == 0)) | ~inputs['second_order']
    _exact(actual[6][stopped], ref.act_dot[stopped])
    held = ~inputs['linear'] | (inputs['delay'] == 0)
    _exact(actual[4][held], ref.delayed_ctrl[held])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,capacity,frames', [
    ('single', 1, 1, 2), ('wrap', 7, 2, 5), ('clocks', 7, 3, 4),
    ('partial', 9, 5, 2), ('limits', 3, 2, 2), ('switch', 129, 3, 3),
])
def test_frames(level, case, nenv, capacity, frames, tmp_path, monkeypatch):
    from neuron_sim.actuation.drives.drive_fractional_delay import kernel as drive

    rng = np.random.default_rng(112 + nenv)
    nu, nv = 4, 2
    kernel = drive.build(nu=nu, nv=nv, capacity=capacity)
    shape = (nenv, nu)
    rows = np.arange(nenv)
    lanes = rows[:, None] + np.arange(nu)
    history = numpy_ref.History(np.zeros((nenv, capacity), 'f'), np.zeros((nenv, capacity, nu), 'f'),
                                np.zeros(nenv, 'i'), np.zeros(nenv, 'i'))
    if case in ('partial', 'switch'):
        for row in rows:
            length = row % (capacity + 1)
            cursor = (row // 2) % capacity
            slots = (cursor - length + np.arange(length)) % capacity
            history.cursor[row], history.length[row] = cursor, length
            history.time[row] = 0.28
            history.ctrl[row] = 19.
            history.time[row, slots] = np.linspace(-0.4, 0.15, length)
            history.ctrl[row, slots] = rng.uniform(-1, 1, (length, nu))
    previous = history, rng.uniform(-.2, .2, shape).astype('f'), rng.uniform(-.4, .4, shape).astype('f')
    reference = numpy_ref.History(*(value.copy() for value in history)), previous[1].copy(), previous[2].copy()
    for frame in range(frames):
        time = np.full(nenv, [.3, .5, .85, 1., 1.4][frame], 'f')
        reset = np.zeros(nenv, bool)
        if case == 'clocks' and frame == 2:
            time[:] = [.5, -.2, 5., .85, .5, .3, 1.]
            reset[4] = True
        if case == 'switch' and frame == 1:
            reset[::11] = True
            time[1::11] = .1
            time[-1] = .3
        ctrl = rng.uniform(-1, 1, shape).astype('f')
        limits = np.tile(np.array([-.8, .8], 'f'), (nu, 1))
        second = (np.arange(nu) + frame) % 2 == 0
        enabled = (lanes + frame) % 5 != 3
        if case == 'limits':
            ctrl[:] = [20, -20, -20, 20]
            limits[1] = [.125, .125]
            enabled[:] = True
            second[:] = frame == 0
        moment = rng.uniform(-2, 2, (nenv, nu, nv)).astype('f')
        moment[~enabled] = np.nan
        delay = np.array([0, .07, .2, .41, 8], 'f')[(lanes + frame) % 5]
        inputs = dict(time=time, ctrl=ctrl, delay=delay, timestep=0. if case == 'single' else .125 + .01 * frame,
                      actrange=limits, gain=np.array([1.5, -1, .5, 2], 'f'), bias=np.array([.2, 0, -.1, .3], 'f'),
                      actuator_moment=moment, linear=(lanes + frame) % 3 != 2, second_order=second,
                      tau_rise=np.array([0, .2, .08, .3], 'f'), tau_release=np.array([.1, .15, .4, 0], 'f'),
                      ctrlrange=np.tile(np.array([-.9, .9], 'f'), (nu, 1)), omega=np.array([2, 3, 4, 5], 'f'),
                      damping=np.array([0, .4, 1, 1.6], 'f'), enabled=enabled, reset=reset)
        ref = numpy_ref.run(history=reference[0], act=reference[1], act_dot=reference[2], **inputs)
        data = drive.bind(history=previous[0], act=previous[1], act_dot=previous[2], **inputs)
        actual = _launch(level, kernel, data, tmp_path / str(frame))
        _check(actual, ref, previous, inputs)
        previous = numpy_ref.History(*actual[:4]), actual[5], actual[6]
        reference = ref.history, ref.act, ref.act_dot


def _inputs(dtype, nenv=1, capacity=4):
    shape = (nenv, 4)
    history = History(np.zeros((nenv, capacity), dtype), np.zeros((nenv, capacity, 4), dtype),
                      np.zeros(nenv, int), np.zeros(nenv, int))
    return dict(history=history, ctrl=np.zeros(shape, dtype), time=np.zeros(nenv, dtype),
                delay=np.zeros(shape, dtype), timestep=0.125,
                act=np.zeros(shape, dtype), act_dot=np.zeros(shape, dtype),
                linear=np.array([True, False, False, True]), second_order=np.array([True, False, True, False]),
                tau_rise=np.array([1, 0.25, 1, 0], dtype), tau_release=np.array([1, 0.5, 1, 0.125], dtype),
                omega=np.array([2, 1, 3, 1], dtype), damping=np.array([0.5, 0, 1.5, 1], dtype),
                ctrlrange=np.tile(np.array([-1, 1], dtype), (4, 1)),
                actrange=np.tile(np.array([-0.5, 0.75], dtype), (4, 1)),
                gain=np.array([2, -1, 0.5, 1], dtype), bias=np.array([0.25, 0, -0.125, 0.5], dtype),
                actuator_moment=np.ones((*shape, 3), dtype))


def _advance(data):
    for value in (*data.values(), *data['history']):
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = run(**data)
    data.update(history=result.history, act=result.act, act_dot=result.act_dot)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('delay, expected', [
    (0, [12]*4), (0.5, [10, 4, 4, 10]), (2, [4]*4), (2.75, [1, 0, 0, 1]), (9, [0]*4),
])
def test_brackets_and_replacement(dtype, delay, expected):
    data = _inputs(dtype, capacity=3)
    for stamp, value in [(-1, 99), (0, 0), (1, -7), (1, 4), (3, 12)]:
        data.update(time=stamp, ctrl=np.full((1, 4), value, dtype), delay=delay)
        result = _advance(data)
    np.testing.assert_array_equal(result.delayed_ctrl, [expected])
    np.testing.assert_array_equal(result.history.time, [[3, 0, 1]])
    np.testing.assert_array_equal(result.history.ctrl, [[[12]*4, [0]*4, [4]*4]])
    np.testing.assert_array_equal(result.history.cursor, [1])
    np.testing.assert_array_equal(result.history.length, [3])


def _record(samples, stamp, ctrl, reset, capacity, delay, linear):
    if reset:
        samples.clear()
    if samples and stamp == samples[-1][0]:
        samples.pop()
    samples.append((stamp, ctrl.astype(float)))
    times, values = zip(*samples[-capacity:], strict=True)
    delayed = []
    for drive, lag in enumerate(delay):
        query = stamp - float(lag)
        if linear[drive]:
            delayed.append(np.interp(query, times, [value[drive] for value in values]))
        else:
            delayed.append(values[max(0, bisect_right(times, query) - 1)][drive])
    return delayed


def _response(data, state, target, restart):
    position, velocity = state
    position[restart] = velocity[restart] = 0
    step = data['timestep']
    for drive, second in enumerate(data['second_order']):
        low, high = map(float, data['actrange'][drive])
        if second:
            freq = float(data['omega'][drive])
            decay = float(data['damping'][drive]) * freq
            transition = expm(step * np.array([[0, 1], [-freq**2, -2 * decay]]))
        for row in np.flatnonzero(data['enabled'][:, drive]):
            start, goal = position[row, drive], target[row, drive]
            if second:
                offset, speed = transition @ [start - goal, velocity[row, drive]]
                end = goal + offset
                if (end >= high and speed > 0) or (end <= low and speed < 0):
                    speed = 0
                velocity[row, drive] = speed
            else:
                lower, upper = map(float, data['ctrlrange'][drive])
                goal = max(lower, min(upper, goal))
                tau = float(data['tau_rise' if goal > start else 'tau_release'][drive])
                end = goal if not tau else goal + (start - goal) * math.exp(-step / tau)
            position[row, drive] = max(low, min(high, end))
    force = np.where(data['enabled'], position * data['gain'] + data['bias'], 0)
    terms = data['actuator_moment'] * force[..., None]
    return (target, position, velocity, force, terms.sum(axis=1)), abs(terms).sum(axis=1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv, capacity', [(1, 1), (7, 2), (129, 5)])
def test_dynamic_trajectory(dtype, nenv, capacity):
    rng = np.random.default_rng(120)
    data = _inputs(dtype, nenv, capacity)
    samples = [[] for _ in range(nenv)]
    state = np.zeros((2, nenv, 4))
    rows = np.arange(nenv)
    maximum = 0
    for frame in range(21):
        step = [0.125, 0.0625, 0.1875, 0.25][frame % 4]
        time = data['time'] + step
        time[(rows + frame) % 13 == 4] -= step
        time[(rows + frame) % 17 == 8] -= 2
        reset = (rows + frame) % 19 == 10
        restart = reset | (time < data['time']) if frame else reset
        shape = data['ctrl'].shape
        data.update(time=time, reset=reset, timestep=step, enabled=rng.random(shape) > 0.15,
                    ctrl=rng.uniform(-2, 2, shape).astype(dtype), linear=rng.random(shape) > 0.5,
                    delay=rng.integers(0, 24, shape).astype(dtype) / 32,
                    actuator_moment=rng.uniform(-1, 1, (*shape, 3)).astype(dtype))
        target = np.empty(shape)
        stamps = np.zeros((nenv, capacity))
        values = np.zeros((nenv, capacity, 4))
        for row, series in enumerate(samples):
            target[row] = _record(series, float(time[row]), data['ctrl'][row], restart[row], capacity,
                                  data['delay'][row], data['linear'][row])
            for index, (stamp, value) in enumerate(series):
                stamps[row, index % capacity] = stamp
                values[row, index % capacity] = value
        expected, scale = _response(data, state, target, restart)
        result = _advance(data)
        lengths = np.array(list(map(len, samples)))
        rings = stamps, values, lengths % capacity, np.minimum(lengths, capacity)
        for actual, reference in zip(result.history, rings, strict=True):
            np.testing.assert_array_equal(actual, reference)
        assert result.history.time.dtype == result.history.ctrl.dtype == dtype
        for actual, reference in zip(result[1:], expected, strict=True):
            assert actual.dtype == dtype and actual.shape == reference.shape
            magnitude = scale if actual is result.qfrc_actuator else abs(reference)
            ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (magnitude + 1))
            assert ratio.max() <= 1, (frame, ratio.max())
            maximum = max(maximum, ratio.max())
        np.testing.assert_array_equal(result.actuator_force[~data['enabled']], 0)
        held = ~data['linear'] | (data['delay'] == 0)
        np.testing.assert_array_equal(result.delayed_ctrl[held], target[held])
        np.testing.assert_array_equal(result.act_dot[:, ~data['second_order']], 0)
        fixed = (state[0] == -0.5) | (state[0] == 0.75)
        np.testing.assert_array_equal(result.act[fixed], state[0][fixed])
        np.testing.assert_array_equal(result.act_dot[state[1] == 0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_records_before_reenable(dtype):
    data = _inputs(dtype)
    data.update(enabled=False, ctrl=np.full((1, 4), 0.5, dtype), time=1)
    first = _advance(data)
    for output in first[2:]:
        np.testing.assert_array_equal(output, 0)
    data.update(enabled=True, ctrl=np.full((1, 4), -0.5, dtype), time=11, delay=[8, 8, 0, 7.5])
    result = _advance(data)
    np.testing.assert_array_equal(result.delayed_ctrl, np.array([[0.3, 0.5, -0.5, 0.25]], dtype))
    assert result.act[0, 3] == 0.25
    assert result.actuator_force[0, 3] == 0.75


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('second', [True, False])
def test_restart_and_zero_step(dtype, second):
    data = _inputs(dtype, 3)
    data.update(time=5, ctrl=np.ones((3, 4), dtype), second_order=second)
    _advance(data)
    data.update(act=np.full((3, 4), 0.25, dtype), act_dot=np.full((3, 4), 0.5, dtype),
                timestep=0, time=[4, 6, 6], reset=[False, True, False], ctrl=np.full((3, 4), -2, dtype), delay=9)
    result = _advance(data)
    np.testing.assert_array_equal(result.delayed_ctrl, [[-2]*4, [-2]*4, [1]*4])
    np.testing.assert_array_equal(result.act, [[0]*4, [0]*4, [0.25]*3 + [0.25 if second else 0.75]])
    np.testing.assert_array_equal(result.act_dot, [[0]*4, [0]*4, [0.5 if second else 0]*4])
    np.testing.assert_array_equal(result.history.length, [1, 1, 2])
    np.testing.assert_array_equal(result.history.time[:2, 1:], 0)
    np.testing.assert_array_equal(result.history.ctrl[:2, 1:], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('key, value', [('delay', -0.1), ('delay', np.nan), ('time', np.inf), ('linear', 2),
                                        ('reset', 1), ('timestep', -1)])
def test_invalid_frame(dtype, key, value):
    data = _inputs(dtype)
    data[key] = value
    with pytest.raises(ValueError):
        run(**data)
