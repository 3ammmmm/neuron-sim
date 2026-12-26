"""Check both execution levels against independent float32 frame histories.

Scalar event-time reference for the batched travel-based update.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_reversal import reference as numpy_ref
from neuron_sim.actuation.drives.drive_reversal import reference as drive_reversal
from tests.support import compiled

BOUND = 16 * float(np.finfo(np.float32).eps)


def _case(case, count):
    drives = 3 if case == 'mixed' else 1
    shape = count, drives
    rng = np.random.default_rng(180)
    data = dict(offset=np.full(shape, 0.625, np.float32), velocity=np.full(shape, -5, np.float32),
                command=np.full(shape, -6, np.float32), side=np.ones(shape, np.int8),
                displacement=np.full(shape, 0.25, np.float32), timestep=np.float32(0.25),
                gap=np.full(drives, 0.5, np.float32), stiffness=np.full(drives, 8, np.float32),
                static_friction=np.full(drives, 3, np.float32), dynamic_friction=np.full(drives, 2, np.float32),
                stribeck_velocity=np.full(drives, 2, np.float32), viscous=np.full(drives, 0.125, np.float32),
                actuator_moment=rng.uniform(-2, 2, (*shape, 2)).astype(np.float32), reset=np.zeros(count, bool))
    if case == 'cross':
        for name in ('offset', 'velocity', 'command', 'side', 'displacement'):
            data[name][1::2] *= -1
        data['displacement'][2:] = 0
    elif case == 'reverse':
        data['velocity'][:] = -0.25
        data['command'][:] = 4
    elif case == 'dwell':
        data['velocity'][:] = 0
        data['command'][:] = 5
        data['reset'][1::2] = True
    elif case == 'disabled':
        for name in ('static_friction', 'dynamic_friction', 'viscous'):
            data[name][:] = 0
    elif case == 'release':
        data['velocity'][:] = -1
    elif case == 'zero_step':
        data['timestep'] = np.float32(0)
        data['velocity'][:] = 1
    elif case == 'touch':
        data['velocity'][:] = 0
        data['offset'][-3:, 0] = [0.25, 0.75, -0.5]
        data['velocity'][-3:, 0] = [1, -1, 0]
        data['side'][-3:, 0] = [0, 1, -1]
    elif case == 'mixed':
        data['gap'][:] = [0.5, 0.25, 0]
        data['stiffness'][:] = [8, 4, 6]
        data['offset'][:] = rng.uniform(-1, 1, shape)
        data['side'][:] = np.sign(data['offset'])
        data['velocity'][:] = rng.uniform(-5, 5, shape)
        data['command'][:] = rng.uniform(-6, 6, shape)
        data['offset'][-1] = [0.625, -0.625, 0.25]
        data['velocity'][-1] = [-5, 5, -1]
        data['side'][-1] = [1, -1, 1]
    return data


def _launch(kernel, data, compiler, folder):
    count = len(data['offset'])
    fields = dict(data)
    for name in kernel.reads:
        if np.ndim(data[name]) == 1 and name != 'reset':
            fields[name] = np.broadcast_to(data[name], data['offset'].shape)
    fields['timestep'] = np.broadcast_to(data['timestep'], (count,))
    batches = kernel.batches(SimpleNamespace(nenv=count, **fields))
    chunks = []
    for batch, args in enumerate(batches):
        if compiler is None:
            result = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(batch)
            artifacts.mkdir(parents=True)
            neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                 simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        chunks.append([field.reshape(128 * kernel.G, -1) for field in result])
    return {name: np.concatenate(parts)[:count] for name, parts in
            zip(kernel.writes, zip(*chunks, strict=True), strict=True)}


def _check(actual, expected, reference):
    free = (expected.side == 0) & (reference['gap'] > 0)
    for name, target in expected._asdict().items():
        result = actual[name]
        assert result.shape == target.shape
        if name == 'side':
            assert result.dtype == np.int32
            np.testing.assert_array_equal(result, target)
            continue
        assert result.dtype == target.dtype == np.float32
        scale = np.abs(target.astype(float))
        if name == 'qfrc_actuator':
            scale = np.abs(reference['actuator_moment'].astype(float) * expected.actuator_force[..., None]).sum(1)
        error = np.abs(result.astype(float) - target)
        ratio = error / (BOUND * (scale + 1))
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
    for name in ('displacement', 'friction_force', 'actuator_force'):
        np.testing.assert_array_equal(actual[name][free], 0)
    np.testing.assert_array_equal(actual['actuator_force'][expected.actuator_force == 0], 0)
    assert np.all(actual['dissipation'] >= 0)
    gap = reference['gap'].astype(float)
    return np.count_nonzero(np.abs(np.abs(expected.offset) - gap) < BOUND * (gap + 1))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), [
    ('cross', 7), ('reverse', 1), ('dwell', 7), ('disabled', 7), ('release', 1), ('zero_step', 1),
    ('touch', 301), ('mixed', 129),
])
def test_reversal(level, case, count, tmp_path):
    from neuron_sim.actuation.drives.drive_reversal import kernel as drive_reversal

    compiler = None
    if level == 'trn2':
        compiler = compiled.fresh()
    data = _case(case, count)
    reference = data.copy()
    kernel = drive_reversal.build(nu=data['offset'].shape[1], nv=data['actuator_moment'].shape[2])
    frames = 3 if case == 'mixed' else 1
    near = 0
    for frame in range(frames):
        if frame:
            data['velocity'] *= -1 if frame == 1 else 0
            data['reset'][:] = False
            data['reset'][::5] = frame == 1
        actual = _launch(kernel, data, compiler, tmp_path / str(frame))
        expected = numpy_ref.advance(**reference)
        near += _check(actual, expected, reference)
        if case == 'cross':
            np.testing.assert_array_equal(actual['side'], -data['side'])
            assert actual['dissipation'][0, 0] != actual['dissipation'][2, 0]
        elif case == 'disabled':
            np.testing.assert_array_equal(actual['actuator_force'], data['command'])
            for name in ('displacement', 'friction_force', 'dissipation'):
                np.testing.assert_array_equal(actual[name], 0)
        elif case == 'dwell':
            np.testing.assert_array_equal(actual['displacement'], np.where(data['reset'][:, None], 0, 0.25))
        elif case == 'zero_step':
            for name in ('offset', 'side', 'displacement'):
                np.testing.assert_array_equal(actual[name], data[name])
            np.testing.assert_array_equal(actual['dissipation'], 0)
        elif case == 'touch':
            np.testing.assert_array_equal(actual['side'][-3:, 0], [1, 0, -1])
        for name in ('offset', 'side', 'displacement'):
            data[name] = actual[name]
            reference[name] = getattr(expected, name)
    total = frames * data['offset'].size
    assert near * 100 <= total


def _reference_case(dtype, count=1, drives=1):
    shape = count, drives
    return dict(offset=np.zeros(shape, dtype), velocity=np.zeros(shape, dtype), command=np.full(shape, 6, dtype),
                side=np.zeros(shape, np.int8), displacement=np.zeros(shape, dtype), timestep=0.25,
                gap=np.full(drives, 0.5, dtype), stiffness=np.full(drives, 8, dtype),
                static_friction=np.full(drives, 3, dtype), dynamic_friction=np.full(drives, 2, dtype),
                stribeck_velocity=np.full(drives, 2, dtype), viscous=np.full(drives, 0.125, dtype),
                actuator_moment=np.full((*shape, 1), -2, dtype), reset=np.zeros(count, bool))


def _scalar(pos, speed, command, previous, preload, dt, gap, spring, static, dynamic, scale, viscous):
    end = pos + speed * dt
    limit = dynamic + (static - dynamic) * math.exp(-(speed / scale) ** 2)
    state = preload if limit and (not gap or previous * pos >= gap) else 0.0
    cuts = [0.0, dt]
    if speed and gap:
        for edge in (-gap, gap):
            hit = (edge - pos) / speed
            if 0 < hit < dt:
                cuts.append(hit)
    cuts.sort()
    loss = 0.0
    for begin, finish in zip(cuts[:-1], cuts[1:], strict=True):
        if abs(pos + speed * (begin + finish) / 2) < gap:
            loss += spring * state**2 / 2
            state = 0.0
            continue
        duration = finish - begin
        loss += viscous * speed**2 * duration
        if speed and limit:
            rate = abs(speed) * spring / limit
            target = speed / rate
            delta = state - target
            decay = math.exp(-rate * duration)
            loss += spring * (target**2 * rate * duration + 2 * target * delta * (1 - decay)
                              + delta**2 * (1 - decay**2) / 2)
            state = target + delta * decay
    side = int(end > 0) - int(end < 0)
    if not gap and not end:
        side = (1 if speed > 0 else -1) if speed else previous
    if gap and (abs(end) < gap or (abs(end) == gap and (speed * side < 0 or (not speed and previous != side)))):
        return end, 0, 0., 0., 0., loss + spring * state**2 / 2
    friction = spring * state + viscous * speed
    force = command - friction
    return end, side, state, friction, side * max(0., side * force) if gap else force, loss


def _reference(data):
    shape = data['offset'].shape
    expected = np.empty((6, *shape))
    for env, drive in np.ndindex(shape):
        previous = 0 if data['reset'][env] else int(data['side'][env, drive])
        preload = 0. if data['reset'][env] else float(data['displacement'][env, drive])
        expected[:, env, drive] = _scalar(
            *(float(data[key][env, drive]) for key in ('offset', 'velocity', 'command')),
            previous, preload, data['timestep'],
            *(float(data[key][drive]) for key in ('gap', 'stiffness', 'static_friction', 'dynamic_friction',
                                                  'stribeck_velocity', 'viscous')))
    contributions = data['actuator_moment'] * expected[4, ..., None]
    return (*expected[:5], contributions.sum(axis=1), expected[5])


def _reference_check(data, reference=None):
    expected = _reference(data if reference is None else reference)
    result = drive_reversal.advance(**data)
    dtype = data['offset'].dtype
    peak = 0.
    for name, actual, target in zip(result._fields, result, expected, strict=True):
        assert actual.shape == target.shape
        if name == 'side':
            assert actual.dtype == np.int8
            np.testing.assert_array_equal(actual, target)
            continue
        assert actual.dtype == dtype
        scale = np.abs(target)
        if name == 'qfrc_actuator':
            scale = np.abs(data['actuator_moment'] * expected[4][..., None]).sum(axis=1)
        ratio = np.abs(actual - target) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert np.max(ratio) <= 1, (name, np.max(ratio))
        peak = max(peak, float(np.max(ratio)))
    free = (expected[1] == 0) & (data['gap'] > 0)
    for field in (result.displacement, result.friction_force, result.actuator_force):
        assert np.all(field[free] == 0)
    assert np.all(result.dissipation >= 0)
    gap = data['gap'].astype(np.float64)
    near = np.abs(np.abs(expected[0]) - gap) < 16 * np.finfo(np.float32).eps * (gap + 1)
    return result, expected, peak, np.count_nonzero(near)


def _report(data, peak, threshold, frames=1):
    total = data['offset'].size * frames
    assert threshold * 100 <= total


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('direction', [-1, 1])
def test_cross_gap(dtype, direction):
    data = _reference_case(dtype, 2)
    data['offset'][:] = direction * 0.625
    data['side'][:] = direction
    data['displacement'][0] = direction * 0.25
    data['velocity'][:] = -direction * 5
    data['command'][:] = -direction * 6
    result, _, peak, threshold = _reference_check(data)
    assert np.all(result.side == -direction)
    assert result.dissipation[0] != result.dissipation[1]
    for field in (result.displacement, result.actuator_force, result.qfrc_actuator):
        assert field[0] == field[1] != 0
    _report(data, peak, threshold)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('speed,previous,expected', [(0, 1, 1), (0, 0, 0), (0, -1, 0), (1, 0, 1), (-1, 1, 0)])
def test_touch(dtype, direction, speed, previous, expected):
    data = _reference_case(dtype, 129)
    data['offset'][:] = direction * 0.875
    data['offset'][-1] = direction * (0.5 - speed * data['timestep'])
    data['velocity'][-1] = direction * speed
    data['command'] *= direction
    data['side'][:] = direction * previous
    data['displacement'][:] = direction * 0.125
    result, _, peak, threshold = _reference_check(data)
    assert result.side[-1] == direction * expected
    if not speed and expected:
        assert result.displacement[-1] == direction * 0.125
    _report(data, peak, threshold)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('mode', ['bilateral', 'frictionless', 'viscous', 'free', 'unload'])
def test_limits(dtype, mode):
    data = _reference_case(dtype)
    data['offset'][:] = 0.75
    data['side'][:] = 1
    data['displacement'][:] = 0.125
    data['velocity'][:] = 1
    if mode == 'bilateral':
        data['gap'][:] = 0
        data['velocity'][:] = -4
    elif mode in ('frictionless', 'viscous'):
        data['static_friction'][:] = data['dynamic_friction'][:] = 0
        if mode == 'frictionless':
            data['viscous'][:] = 0
    elif mode == 'free':
        data['offset'][:] = 0
    else:
        data['command'][:] = -6
    result, _, peak, threshold = _reference_check(data)
    if mode in ('free', 'unload'):
        assert result.actuator_force.item() == result.qfrc_actuator.item() == 0
    if mode in ('free', 'frictionless'):
        assert result.dissipation.item() == result.displacement.item() == 0
    if mode == 'frictionless':
        np.testing.assert_array_equal(result.actuator_force, data['command'])
    _report(data, peak, threshold)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_cycles(dtype, count):
    data = _reference_case(dtype, count, 3)
    data['gap'][:] = [0.5, 0.25, 0]
    data['stiffness'][:] = [8, 4, 6]
    data['offset'][:] = [0.0625, -0.0625, 0.125]
    data['actuator_moment'] = np.random.default_rng(80).uniform(-2, 2, (count, 3, 2)).astype(dtype)
    reference = data.copy()
    peak = 0.
    threshold = 0
    rates = ([1] * 6 + [-1] * 12 + [1] * 6) * 2
    for frame, rate in enumerate(rates):
        data['velocity'][:] = rate * np.array([1, -1, 2], dtype)
        data['command'][:] = 5 * data['velocity']
        data['reset'][:] = False
        data['reset'][-1] = frame == 4
        for key in ('offset', 'side', 'displacement'):
            data[key].flags.writeable = False
        result, expected, ratio, near = _reference_check(data, reference)
        threshold += near
        peak = max(peak, ratio)
        for index, key in enumerate(('offset', 'side', 'displacement')):
            data[key] = result[index]
            reference[key] = expected[index]
    _report(data, peak, threshold, len(rates))
