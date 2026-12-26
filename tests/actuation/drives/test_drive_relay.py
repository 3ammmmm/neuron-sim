"""Frame-by-frame scalar relay and analytical constant-input response, and replay of physical relay launches
against the float32 frame reference."""

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_relay import reference as drive_relay
from neuron_sim.actuation.drives.drive_relay import reference as numpy_ref

LIMIT = 16 * np.finfo(np.float32).eps


def _reference_inputs(dtype, nenv):
    shape = (nenv, 4)
    rng = np.random.default_rng(49)
    return dict(
        mode=np.zeros(shape, np.int8), elapsed=np.zeros(shape, dtype), act=np.zeros(shape, dtype),
        ctrl=np.zeros(shape, dtype), feedback=rng.integers(-12, 13, shape).astype(dtype) / 8,
        actuator_moment=rng.uniform(-1, 1, (*shape, 3)).astype(dtype), timestep=0.125,
        engage=np.array([1, 1.5, 1, 0.75], dtype), release=np.array([0.25, 0.5, 0.25, 0.125], dtype),
        min_dwell=np.array([3, 5, 1, 7], dtype) / 16, tau=np.array([0, 0.3, 0.125, 1], dtype),
        gain=np.array([2, -1.25, 0.5, 3], dtype), enabled=np.ones(shape, bool), reset=np.zeros(nenv, bool),
    )


def _reference(data):
    mode = data['mode'].copy()
    age = data['elapsed'].astype(float)
    act = data['act'].astype(float)
    force = np.zeros_like(act)
    load = np.zeros((len(mode), 3))
    dt = float(data['timestep'])
    near = 0
    points = 0
    for env, drive in np.ndindex(mode.shape):
        slot = env, drive
        if data['reset'][env]:
            mode[slot] = age[slot] = act[slot] = 0
        if not data['enabled'][slot]:
            continue
        points += 1
        high, low, dwell, tau, gain = (float(data[key][drive]) for key in
                                      ('engage', 'release', 'min_dwell', 'tau', 'gain'))
        error = float(data['ctrl'][slot]) - float(data['feedback'][slot])
        eps = 16 * np.finfo(np.float32).eps
        if (abs(age[slot] - dwell) < eps * (dwell + 1)
                or abs(abs(error) - high) < eps * (high + 1)
                or abs(abs(error) - low) < eps * (low + 1)):
            near += 1
        state = mode[slot]
        if age[slot] >= dwell:
            if error > 0 and error >= high:
                state = 1
            elif error < 0 and error <= -high:
                state = -1
            elif (state == 1 and error <= low) or (state == -1 and error >= -low):
                state = 0
        if state != mode[slot]:
            mode[slot] = state
            age[slot] = 0
        age[slot] += dt
        decay = math.exp(-dt / tau) if tau else 0.0
        act[slot] = decay * act[slot] + (1 - decay) * state
        force[slot] = gain * act[slot]
        load[env] += force[slot] * data['actuator_moment'][slot].astype(float)
    return (mode, age, act, force, load), near, points


def _trajectory(data, frames):
    dtype = data['act'].dtype
    peak = near = points = 0
    for dt in frames:
        data['timestep'] = dt
        expected, count, total = _reference(data)
        near += count
        points += total
        before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
        result = drive_relay.run(**data)
        for key, saved in before.items():
            np.testing.assert_array_equal(data[key], saved)
        np.testing.assert_array_equal(result.mode, expected[0], strict=True)
        np.testing.assert_array_equal(result.elapsed, expected[1])
        inactive = ~data['enabled']
        np.testing.assert_array_equal(result.act[inactive], expected[2][inactive])
        assert not result.actuator_force[inactive].any()
        direct = data['enabled'] & (data['tau'] == 0)
        np.testing.assert_array_equal(result.act[direct], expected[0][direct])
        for actual, reference in zip(result[1:], expected[1:], strict=True):
            assert actual.dtype == dtype and actual.shape == reference.shape
            bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
            ratio = np.abs(actual.astype(float) - reference) / bound
            assert np.all(ratio <= 1)
            peak = max(peak, ratio.max())
        data.update(mode=result.mode, elapsed=result.elapsed, act=result.act)
    assert 100 * near <= points


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('pattern', ['jitter', 'reverse', 'interrupt', 'chatter'])
def test_history(dtype, nenv, pattern):
    data = _reference_inputs(dtype, nenv)
    rows = np.arange(nenv)
    sign = np.where(rows[:, None] % 2, -1, 1)

    def frames():
        for frame in range(32):
            if pattern == 'jitter':
                edge = data['engage'] if frame % 16 < 8 else data['release']
                error = edge + (-1 if frame % 2 else 1) / 16
            elif pattern == 'chatter':
                error = -2 if frame % 2 else 2
            else:
                error = [2, -2, 0, 2][frame // 8]
            if pattern == 'interrupt':
                data['reset'][:] = (rows + frame) % 11 == 6
                data['enabled'][:] = (rows[:, None] + np.arange(4) + frame) % 5 != 0
                if frame == 17:
                    data['enabled'][:] = False
            data['ctrl'][:] = data['feedback'] + sign * error
            data['ctrl'][~data['enabled']] = np.nan
            yield (0.125, 0.25, 0, 0.125, 0.375)[frame % 5]

    _trajectory(data, frames())


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_history(dtype):
    data = _reference_inputs(dtype, 7)
    data['mode'][:] = -1
    data['act'][:] = -0.75
    data['elapsed'][:] = 0.5
    data['reset'][::2] = True
    data['enabled'][:] = False
    data['feedback'][:] = np.nan
    data['actuator_moment'][:] = np.nan
    result = drive_relay.run(**data)
    for value, original in zip(result[:3], ('mode', 'elapsed', 'act'), strict=True):
        assert not value[::2].any()
        np.testing.assert_array_equal(value[1::2], data[original][1::2], strict=True)
    assert not result.actuator_force.any() and not result.qfrc_actuator.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('initial,error,high,low,age,dwell,dt,want', [
    (0, 1, 1, 0.25, 1, 0.5, 0.125, 1),
    (0, -1, 1, 0.25, 1, 0.5, 0.125, -1),
    (1, 0.25, 1, 0.25, 1, 0.5, 0.125, 0),
    (-1, -0.25, 1, 0.25, 1, 0.5, 0.125, 0),
    (-1, 1, 1, 1, 1, 0.5, 0.125, 1),
    (1, 0, 0, 0, 1, 0.5, 0.125, 0),
    (1, -2, 1, 0.25, 0.5, 0.5, 0.125, -1),
    (1, -2, 1, 0.25, 0.25, 0.5, 1, 1),
    (0, 2, 1, 0.25, 0, 0, 0, 1),
    (1, -0.5, 1, 0.25, 1, 0.5, 0.125, 0),
])
def test_switch_boundary(dtype, initial, error, high, low, age, dwell, dt, want):
    data = _reference_inputs(dtype, 129)
    data['elapsed'][:] = 1
    data['ctrl'][:] = data['feedback'] + 2
    data['mode'][0, 0] = initial
    data['elapsed'][0, 0] = age
    data['ctrl'][0, 0] = data['feedback'][0, 0] + error
    data['engage'][0], data['release'][0], data['min_dwell'][0] = high, low, dwell
    _trajectory(data, [dt])
    assert data['mode'][0, 0] == data['act'][0, 0] == want
    assert data['elapsed'][0, 0] == (age if want == initial else 0) + dt


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,value', [
    ('mode', 2), ('elapsed', -1), ('act', np.nan), ('ctrl', np.inf), ('feedback', np.nan),
    ('actuator_moment', np.inf), ('engage', 0.125), ('release', -1), ('min_dwell', -1),
    ('tau', -1), ('gain', np.nan), ('timestep', -1), ('timestep', np.inf), ('timestep', [1]),
    ('enabled', 1), ('reset', 0),
])
def test_invalid(dtype, field, value):
    data = _reference_inputs(dtype, 1)
    if field in ('enabled', 'reset', 'timestep'):
        data[field] = value
    else:
        data[field].flat[0] = value
    with pytest.raises(ValueError):
        drive_relay.run(**data)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launches(request, monkeypatch, tmp_path):
    import nki

    from neuron_sim.actuation.drives.drive_relay import kernel as device

    batches = []
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(kernel, args, suffix=''):
        assert kernel.sbuf_peak <= device.conv.CAPACITY
        if request.param == 'nki':
            outputs = nki.simulate(kernel.function)(*args)
        else:
            folder = tmp_path / f'{len(batches)}{suffix}'
            folder.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            counts = Counter()
            for line in (folder / 'sg00/instruction_stats.txt').read_text().splitlines():
                cells = line.split('│')
                if len(cells) >= 3 and cells[2].strip().isdigit():
                    counts[cells[1].strip()] += int(cells[2])
        assert outputs[0].dtype == np.int32 and np.isin(outputs[0], [-1, 0, 1]).all()
        assert all(field.dtype == np.float32 for field in outputs[1:])
        return outputs

    def launch(kernel, *args):
        outputs = execute(kernel, args)
        if request.node.callspec.params['scenario'] == 'tail' and len(batches) == 1:
            changed = tuple(field.copy() for field in args)
            for field in changed:
                field[1:] = 0
            for original, perturbed in zip(outputs, execute(kernel, changed, '-padding'), strict=True):
                np.testing.assert_array_equal(original[0].view('u4'), perturbed[0].view('u4'), strict=True)
        batches.append(outputs)
        return outputs

    monkeypatch.setattr(device.conv.Kernel, 'simulate_batch', launch)
    return batches


def _inputs(nenv, nv):
    rng = np.random.default_rng(149 + nenv)
    shape = (nenv, 4)
    feedback = rng.integers(-4, 5, shape).astype(np.float32) / 8
    error = rng.choice([-2., -.625, -.125, .125, .625, 2.], shape).astype(np.float32)
    return dict(mode=rng.integers(-1, 2, shape, dtype=np.int8), elapsed=np.full(shape, .8, np.float32),
                act=rng.uniform(-1, 1, shape).astype(np.float32), ctrl=feedback + error, feedback=feedback,
                actuator_moment=rng.uniform(-1, 1, (*shape, nv)).astype(np.float32), timestep=.125,
                engage=np.array([1, 1.5, 1, .75], np.float32), release=np.array([.25, .5, .25, .375], np.float32),
                min_dwell=np.array([.19, .32, .06, .43], np.float32), tau=np.array([0, .3, .125, 1], np.float32),
                gain=np.array([2, -1.25, .5, 3], np.float32), enabled=np.ones(shape, bool), reset=np.zeros(nenv, bool))


def _check(data, launches):
    from neuron_sim.actuation.drives.drive_relay import kernel as device

    expected = numpy_ref.run(**data)
    before = len(launches)
    actual = device.run(**data)
    nenv = len(data['mode'])
    assert len(launches) - before == (nenv + 127) // 128
    if nenv % 128:
        for first, last in zip(launches[before], launches[-1], strict=True):
            tail = last[nenv % 128:]
            np.testing.assert_array_equal(tail, np.broadcast_to(first[0], tail.shape), strict=True)
    np.testing.assert_array_equal(actual.mode, expected.mode, strict=True)
    np.testing.assert_array_equal(actual.elapsed.view('u4'), expected.elapsed.view('u4'), strict=True)
    enabled = data['enabled']
    fixed = ~enabled | (data['tau'] == 0) | (data['timestep'] == 0)
    for result, target in zip(actual[2:4], expected[2:4], strict=True):
        np.testing.assert_array_equal(result[fixed].view('u4'), target[fixed].view('u4'), strict=True)
    moment = np.where(enabled[..., None], data['actuator_moment'], 0).astype(float)
    terms = np.abs(moment * expected.actuator_force[..., None]).sum(axis=1)
    for name in expected._fields[2:]:
        result, target = getattr(actual, name), getattr(expected, name)
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        scale = terms if name == 'qfrc_actuator' else np.abs(target.astype(float))
        delta = np.abs(result.astype(float) - target)
        ratio = delta / (LIMIT * (1 + scale))
        assert np.all(ratio <= 1)
    age = np.where(data['reset'][:, None], 0, data['elapsed'])
    error = np.abs(np.where(enabled, data['ctrl'], 0) - np.where(enabled, data['feedback'], 0))
    near = np.zeros_like(enabled)
    for value, threshold in ((age, data['min_dwell']), (error, data['engage']), (error, data['release'])):
        near |= np.abs(value - threshold) < LIMIT * (1 + threshold)
    count = np.count_nonzero(near & enabled)
    assert count * 100 <= enabled.sum()
    data.update(mode=actual.mode, elapsed=actual.elapsed, act=actual.act)


@pytest.mark.parametrize('scenario,nenv', [('single', 1), ('mixed', 7), ('tail', 129), ('engage', 129),
                                          ('release', 129), ('ties', 129), ('dwell', 129), ('reverse', 7),
                                          ('reset', 7), ('disabled', 7), ('zero_dt', 7), ('slow', 7)])
def test_frame(launches, scenario, nenv):
    data = _inputs(nenv, 1 if scenario == 'single' else 3)
    if scenario in ('engage', 'release', 'dwell'):
        key = 'min_dwell' if scenario == 'dwell' else scenario
        threshold = data[key][0]
        values = [np.nextafter(threshold, np.float32(0)), threshold, np.nextafter(threshold, np.float32(2))]
        data['mode'][:3, 0] = 1
        data['feedback'][:3, 0] = 0
        if scenario == 'dwell':
            data['elapsed'][:3, 0] = values
            data['ctrl'][:3, 0] = -2
        else:
            data['ctrl'][:3, 0] = np.array(values) * (-1 if scenario == 'engage' else 1)
    elif scenario == 'ties':
        data['release'][0] = data['engage'][0]
        data['release'][1] = data['engage'][1] = 0
        data['mode'][0] = 1
        data['ctrl'][0, :2] = data['feedback'][0, :2] + [-1, 0]
    elif scenario == 'tail':
        data['reset'][-1] = True
        data['enabled'][-1, 1::2] = False
        data['min_dwell'][0] = 0
        data['ctrl'][-1] = 4
    elif scenario == 'reset':
        data['reset'][::2] = True
        data['enabled'][:, 1] = False
        data['elapsed'][::2] = np.nan
        data['act'][::2] = np.inf
    elif scenario == 'disabled':
        data['enabled'][::2] = False
        data['enabled'][:, 2] = False
        for key in ('ctrl', 'feedback', 'actuator_moment'):
            data[key][~data['enabled']] = np.nan
    elif scenario == 'zero_dt':
        data['timestep'] = 0.
    elif scenario == 'slow':
        data['tau'][:] = [1e-4, 100, 1e4, 1e6]
    elif scenario == 'reverse':
        data['min_dwell'][:] = [.19, .19, .06, .06]
        data['mode'][:] = -1
        for signal in (2., -2., -2., 2., .125):
            data['ctrl'][:] = data['feedback'] + signal
            _check(data, launches)
        return
    _check(data, launches)
