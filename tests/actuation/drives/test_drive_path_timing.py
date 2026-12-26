"""Direct feasibility enumeration and analytic path timing checks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_path_timing import reference as drive_path_timing
from neuron_sim.actuation.drives.drive_path_timing import reference as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, reference, dtype):
    expected = np.asarray(reference, np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1


def _step(dtype, **changes):
    args = dict(inertia=np.ones((1, 1, 1), dtype), qpos=0, tangent=1, curvature=0, qfrc_bias=0,
                phase=0, speed=0, endpoint=10, timestep=0.25, velocity_min=-1, velocity_max=1,
                force_min=-2, force_max=2)
    args.update(changes)
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        return drive_path_timing.step(**args)


@pytest.mark.parametrize('direction', [1, -1])
def test_analytic_trapezoid(dtype, direction):
    history = (0, 0)
    position = 3
    for phase, speed, accel in [(1, 2, 2), (3, 4, 2), (5, 4, 0), (7, 4, 0), (8, 2, -2), (8, 0, -2), (8, 0, 0)]:
        result = _step(dtype, phase=history[0], speed=history[1], qpos=position, endpoint=direction,
                       tangent=-2, velocity_min=-2, velocity_max=2, force_min=-4, force_max=4)
        assert result.feasible.item()
        np.testing.assert_array_equal(result.phase, [direction * phase / 8])
        np.testing.assert_array_equal(result.speed, [direction * speed / 4])
        np.testing.assert_array_equal(result.acceleration, [direction * accel])
        np.testing.assert_array_equal(result.target_qpos, [[3 - direction * phase / 4]])
        np.testing.assert_array_equal(result.target_qvel, [[-direction * speed / 2]])
        np.testing.assert_array_equal(result.target_qacc, [[-2 * direction * accel]])
        np.testing.assert_array_equal(result.qfrc_inverse, result.target_qacc)
        history, position = result.history, result.target_qpos
        for saved, output in zip(history, (result.phase, result.speed), strict=True):
            assert not np.shares_memory(saved, output)
            np.testing.assert_array_equal(saved, output)


@pytest.mark.parametrize('direction', [1, -1])
def test_fractional_stop(dtype, direction):
    history = (0, 0)
    for next_speed, next_phase in [(1.25, 1.25), (0.25, 1.5), (0, 1.5)]:
        result = _step(dtype, speed=history[1], phase=history[0], timestep=1, endpoint=direction * 1.5,
                       force_min=-1 if direction > 0 else -4, force_max=4 if direction > 0 else 1,
                       velocity_min=-5, velocity_max=5)
        np.testing.assert_array_equal(result.speed, [direction * next_speed])
        np.testing.assert_array_equal(result.phase, [direction * next_phase])
        history = result.history


def test_decimal_timestep_stop(dtype):
    history = (0, 0)
    for index in range(15):
        result = _step(dtype, phase=history[0], speed=history[1], endpoint=1, timestep=0.1)
        assert result.feasible.item()
        ticks = min(index + 1, 5, 14 - index)
        _reference_check(result.speed, [ticks / 5], dtype)
        history = result.history
    np.testing.assert_array_equal(history[0], [1])
    np.testing.assert_array_equal(history[1], [0])


@pytest.mark.parametrize('return_to_zero', [False, True])
def test_endpoint_sweep(dtype, return_to_zero):
    endpoint = np.linspace(0.01, 2, 200, dtype=dtype)
    endpoint[::2] *= -1
    start = np.zeros_like(endpoint)
    if return_to_zero:
        start, endpoint = endpoint, start
    history = (start, 0)
    for _ in range(26):
        result = _step(dtype, inertia=np.ones((200, 1, 1), dtype), phase=history[0], speed=history[1],
                       endpoint=endpoint, timestep=0.1)
        assert result.feasible.all()
        assert np.all(result.phase >= np.minimum(history[0], endpoint))
        assert np.all(result.phase <= np.maximum(history[0], endpoint))
        assert np.all(np.abs(result.qfrc_inverse) <= 2)
        history = result.history
    np.testing.assert_array_equal(history[0], endpoint)
    np.testing.assert_array_equal(history[1], 0)


def test_flat_path(dtype):
    result = _step(dtype, tangent=0, qpos=3, qfrc_bias=1, endpoint=-2)
    assert result.feasible.item()
    np.testing.assert_array_equal(result.acceleration_min, [-np.inf])
    np.testing.assert_array_equal(result.acceleration_max, [np.inf])
    np.testing.assert_array_equal(result.phase, [-2])
    np.testing.assert_array_equal(result.target_qpos, [[3]])
    np.testing.assert_array_equal(result.target_qvel, [[0]])
    np.testing.assert_array_equal(result.target_qacc, [[0]])
    np.testing.assert_array_equal(result.qfrc_inverse, [[1]])


def test_switch_limiting_axis(dtype):
    mass = np.eye(2, dtype=dtype)[None]
    first = _step(dtype, inertia=mass, tangent=[1, -2], velocity_min=[-5, -1.5], force_max=[2, 9], force_min=-8)
    np.testing.assert_array_equal(first.acceleration_max, [2])
    np.testing.assert_array_equal(first.target_qpos, [[0.125, -0.25]])
    np.testing.assert_array_equal(first.target_qvel, [[0.5, -1]])
    second = _step(dtype, inertia=mass, tangent=[1, -2], velocity_min=[-5, -1.5], force_max=[2, 9],
                   force_min=-8, phase=first.history[0], speed=first.history[1], qpos=first.target_qpos)
    np.testing.assert_array_equal(second.acceleration_max, [1])
    np.testing.assert_array_equal(second.target_qpos, [[0.3125, -0.625]])
    np.testing.assert_array_equal(second.target_qvel, [[0.75, -1.5]])
    np.testing.assert_array_equal(second.qfrc_inverse, [[1, -2]])


@pytest.mark.parametrize('direction', [-1, 1])
def test_enumerated_coupled_interval(dtype, direction):
    mass = np.array([[2, 1], [1, 3]])
    tangent = np.array([1, -1])
    curvature = np.array([2, -1])
    bias = np.array([0.75, -0.5])
    speed = direction * 0.5
    grid = np.arange(-4096, 4097) / 256
    velocity = (speed + grid[:, None] / 4) * tangent
    force = (grid[:, None] * tangent + curvature * speed**2) @ mass.T + bias
    valid = np.all((velocity >= [-1, -2]) & (velocity <= [2, 1]) &
                   (force >= [-3, -4]) & (force <= [3, 5]), axis=1)
    candidates = grid[valid]
    result = _step(dtype, inertia=mass[None].astype(dtype), tangent=tangent, curvature=curvature,
                   speed=speed, endpoint=direction * 10, qfrc_bias=bias, velocity_min=[-1, -2],
                   velocity_max=[2, 1], force_min=[-3, -4], force_max=[3, 5])
    assert result.feasible.item()
    np.testing.assert_array_equal(result.acceleration_min, [candidates.min()])
    np.testing.assert_array_equal(result.acceleration_max, [candidates.max()])
    index = -1 if direction > 0 else 0
    np.testing.assert_array_equal(result.acceleration, [candidates[index]])
    np.testing.assert_array_equal(result.qfrc_inverse, force[valid][[index]])
    np.testing.assert_array_equal(result.target_qvel, velocity[valid][[index]])
    delta = (speed + candidates[index] / 4) / 4
    np.testing.assert_array_equal(result.target_qpos, [tangent * delta + curvature * delta**2 / 2])


def test_zero_slope_coupling(dtype):
    result = _step(dtype, inertia=np.array([[[2, 1], [1, 2]]], dtype), tangent=[1, -2],
                   curvature=[0, 1], speed=0.5, force_min=[0.25, -4], force_max=[0.25, 5],
                   velocity_min=-5, velocity_max=5)
    assert result.feasible.item()
    np.testing.assert_array_equal(result.acceleration_max, [1.5])
    np.testing.assert_array_equal(result.qfrc_inverse, [[0.25, -4]])


def test_zero_tangent_and_disabled(dtype):
    result = _step(dtype, inertia=np.array([[[2, 1, 1], [1, 2, 1], [1, 1, 2]]], dtype),
                   tangent=[0, 1, 100], curvature=[2, 0, 100], speed=0.5, qpos=[1, 2, 3],
                   force_max=[2, 8, -1], enabled=[True, True, False])
    assert result.feasible.item()
    np.testing.assert_array_equal(result.acceleration, [1])
    np.testing.assert_array_equal(result.target_qpos, [[1 + (3 / 16)**2, 2 + 3 / 16, 3]])
    np.testing.assert_array_equal(result.target_qvel, [[0, 0.75, 0]])
    np.testing.assert_array_equal(result.target_qacc, [[0.5, 1, 0]])
    np.testing.assert_array_equal(result.qfrc_inverse, [[2, 2.5, 0]])


def test_mixed_rejections(dtype):
    result = _step(dtype, inertia=np.broadcast_to(np.eye(2, dtype=dtype), (7, 2, 2)),
                   phase=1, speed=1, qpos=[3, 4], enabled=np.arange(7)[:, None] != 0,
                   endpoint=[10, 10, 10, 10, 1.0625, 10, 10],
                   tangent=[[1, 1], [0, 1], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1]],
                   velocity_min=np.where(np.arange(7)[:, None] == 1, 0.5, -1),
                   qfrc_bias=[[0, 0], [0, 0], [3, 0], [3, -3], [0, 0], [-3, 0], [0, 0]])
    np.testing.assert_array_equal(result.feasible, [False] * 6 + [True])
    assert np.all(result.acceleration_min[1:4] > result.acceleration_max[1:4])
    np.testing.assert_array_equal(result.history[0], [1] * 6 + [1.25])
    np.testing.assert_array_equal(result.history[1], np.ones(7))
    np.testing.assert_array_equal(result.target_qpos[:6], [[3, 4]] * 6)
    for output in (result.acceleration, result.target_qvel, result.target_qacc, result.qfrc_inverse):
        np.testing.assert_array_equal(output[:6], 0)


def test_short_step_cannot_stop(dtype):
    result = _step(dtype, speed=1, timestep=1e-7, endpoint=1e-8)
    assert not result.feasible.item()
    np.testing.assert_array_equal(result.phase, [0])
    np.testing.assert_array_equal(result.speed, [1])


def test_reverse_command(dtype):
    history = (0, 1)
    for position, speed in [(0.125, 0.5), (0.125, 0), (0, -0.5), (-0.25, -1)]:
        result = _step(dtype, phase=history[0], speed=history[1], endpoint=-5)
        np.testing.assert_array_equal(result.phase, [position])
        np.testing.assert_array_equal(result.speed, [speed])
        history = result.history


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch(dtype, nenv):
    rng = np.random.default_rng(409)
    mass = np.broadcast_to(np.array([[2, .5], [.5, 1.5]], dtype), (nenv, 2, 2))
    direction = rng.choice([-1, 1], nenv)
    dt = rng.uniform(.1, .3, nenv).astype(dtype)
    bias = rng.uniform(-.5, .5, (nenv, 2)).astype(dtype)
    start = rng.uniform(-1, 1, (nenv, 2)).astype(dtype)
    originals = [value.copy() for value in (mass, dt, bias, start)]
    result = _step(dtype, inertia=mass, tangent=[1, -2], qpos=start, qfrc_bias=bias, timestep=dt,
                   endpoint=direction * 10, velocity_min=-4, velocity_max=4, force_min=-3, force_max=3)
    assert result.feasible.all()
    load = bias.astype(np.float64)
    low, high = (load[:, 1] - 3) / 2.5, (load[:, 1] + 3) / 2.5
    accel = np.where(direction > 0, high, low)
    speed = accel * dt
    phase = speed * dt
    _reference_check(result.acceleration_min, low, dtype)
    _reference_check(result.acceleration_max, high, dtype)
    _reference_check(result.acceleration, accel, dtype)
    _reference_check(result.speed, speed, dtype)
    _reference_check(result.phase, phase, dtype)
    _reference_check(result.target_qpos, start + np.column_stack((phase, -2 * phase)), dtype)
    _reference_check(result.target_qvel, np.column_stack((speed, -2 * speed)), dtype)
    _reference_check(result.target_qacc, np.column_stack((accel, -2 * accel)), dtype)
    _reference_check(result.qfrc_inverse, np.column_stack((load[:, 0] + accel, -3 * direction)), dtype)
    for value, original in zip((mass, dt, bias, start), originals, strict=True):
        np.testing.assert_array_equal(value, original)


@pytest.mark.parametrize('changes', [dict(timestep=0), dict(velocity_max=-2), dict(force_min=3),
                                     dict(enabled=1), dict(speed=np.nan)])
def test_bad_inputs(changes):
    with pytest.raises(ValueError):
        _step(np.float64, **changes)


def _case(case, nenv):
    axes = 1 if case == 'brake' else 3 if case == 'tail' else 2
    data = dict(inertia=np.tile(np.eye(axes, dtype=np.float32), (nenv, 1, 1)), qpos=0, tangent=1, curvature=0,
                qfrc_bias=0, phase=0, speed=0, endpoint=5, timestep=.25, velocity_min=-5, velocity_max=5,
                force_min=-8, force_max=8, enabled=True)
    if case == 'brake':
        data.update(endpoint=[1.5, -1.5, 0, .25, -.25, 3, -3], timestep=1, qpos=.5, tangent=-1,
                    force_min=np.array([-4, -1, -1, -1, -1, -1, -1])[:, None],
                    force_max=np.array([1, 4, 1, 1, 1, 1, 1])[:, None])
    elif case == 'switch':
        data.update(tangent=[1, -2], velocity_min=[-5, -1.5], force_max=[2, 9])
    elif case == 'coupled':
        data['inertia'][:] = [[2, 1], [1, 3]]
        data.update(tangent=[1, -1], curvature=[2, -1], qfrc_bias=[.75, -.5], qpos=[.5, 1],
                    speed=np.linspace(-.75, .75, nenv), endpoint=[-1, 1, -2, 2, -3, 3, -4],
                    force_min=[-3, -4], force_max=[3, 4])
    elif case == 'flat':
        data.update(tangent=0, qpos=[2, -3], qfrc_bias=[[1, 2], [9, 0], [0, -9], [0, 0], [0, 0], [0, 0], [0, 9]],
                    velocity_min=np.array([-1, -1, -1, 1, -1, -1, -1])[:, None], endpoint=-2,
                    enabled=np.array([[1, 1], [1, 1], [1, 1], [1, 1], [0, 0], [0, 1], [1, 0]], bool))
    elif case == 'unsafe':
        data.update(phase=.5, speed=[2, -2, 1, -1, 0, 0, 0], endpoint=[.51, .49, .5, .5, 2, -1, .5],
                    force_min=-1, force_max=1, qpos=[3, -1],
                    velocity_min=[[0, 0], [-5, -5], [-5, -5], [-5, -5], [1, 0], [-5, 2], [-5, -5]])
    elif case == 'tail':
        rng = np.random.default_rng(198)
        data['inertia'][:] = [[2, .25, -.5], [.25, 1.5, 0], [-.5, 0, 3]]
        for name in ('qpos', 'tangent', 'curvature', 'qfrc_bias'):
            data[name] = rng.uniform(-1, 1, (nenv, axes)).astype(np.float32)
        data.update(enabled=rng.random((nenv, axes)) > .2, speed=rng.uniform(-.5, .5, nenv),
                    endpoint=rng.uniform(-3, 3, nenv), timestep=.2, force_min=-3, force_max=4)
    return data


def _launch(kernel, data, compiler, folder):
    nenv = len(data['inertia'])
    inputs = SimpleNamespace(nenv=nenv)
    for name, shape in zip(kernel.reads, kernel.shapes, strict=True):
        size = (nenv,) if name in ('phase', 'speed', 'endpoint', 'timestep') else (nenv, shape[2])
        setattr(inputs, name, data[name] if name == 'inertia' else np.broadcast_to(data[name], size))
    batches = []
    for index, args in enumerate(kernel.batches(inputs)):
        if compiler is None:
            outputs = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(index)
            artifacts.mkdir(parents=True)
            path, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
            assert path and Path(path).stat().st_size > 0
        batches.append(outputs)
    result = {}
    for name, chunks in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        array = np.concatenate(chunks).reshape(-1, chunks[0].shape[2])[:nenv]
        if name == 'feasible':
            assert array.dtype == np.int32 and np.isin(array, [0, 1]).all()
            array = array.astype(bool)
        result[name] = array if name.startswith('target_') or name == 'qfrc_inverse' else array[:, 0]
    return result


def _check(actual, expected, data):
    reference = expected._asdict()
    reference['history_phase'], reference['history_speed'] = reference.pop('history')
    assert actual.keys() == reference.keys()
    np.testing.assert_array_equal(actual['feasible'], expected.feasible)
    held = ~expected.feasible
    fixed = held[:, None] | ~np.broadcast_to(data['enabled'], expected.target_qpos.shape)
    for name, target in reference.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'feasible':
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        if name not in ('acceleration_min', 'acceleration_max'):
            mask = fixed if target.ndim == 2 else held
            np.testing.assert_array_equal(value[mask], target[mask])
        error = np.abs(value[finite].astype(float) - target[finite])
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + np.abs(target[finite].astype(float))))
        assert np.all(ratio <= 1), (name, ratio.max())
    arrived = expected.phase == data['endpoint']
    np.testing.assert_array_equal(actual['phase'][arrived], expected.phase[arrived])
    for name in ('phase', 'speed'):
        saved = actual['history_' + name]
        assert not np.shares_memory(actual[name], saved)
        np.testing.assert_array_equal(actual[name], saved)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv', 'frames'), [
    ('switch', 1, 3), ('brake', 7, 4), ('coupled', 7, 1), ('flat', 7, 1), ('unsafe', 7, 1), ('tail', 129, 1),
])
def test_timing(level, case, nenv, frames, tmp_path):
    from neuron_sim.actuation.drives.drive_path_timing import kernel as timing

    compiler = None
    if level == 'trn2':
        compiler = compiled.fresh()
    data = _case(case, nenv)
    reference = data.copy()
    kernel = timing.build(nv=data['inertia'].shape[1])
    for frame in range(frames):
        if case == 'switch' and frame == 2:
            for inputs in (data, reference):
                inputs.update(tangent=[-1, 3], curvature=[.5, 2], enabled=[True, False], qfrc_bias=[1, 20])
        actual = _launch(kernel, data, compiler, tmp_path / str(frame))
        expected = numpy_ref.step(**reference)
        _check(actual, expected, reference)
        if case == 'switch' and frame < 2:
            np.testing.assert_array_equal(actual['acceleration_max'], [2 - frame])
            np.testing.assert_array_equal(actual['target_qvel'], [[.5, -1]] if frame == 0 else [[.75, -1.5]])
        if case == 'flat':
            np.testing.assert_array_equal(actual['feasible'], [True, False, False, False, False, True, True])
        if case == 'brake':
            speed = (1.25, .25, 0., 0.)[frame]
            np.testing.assert_array_equal(actual['speed'][:2], [speed, -speed])
        if case == 'unsafe':
            np.testing.assert_array_equal(actual['feasible'], [False] * 6 + [True])
        data.update(phase=actual['history_phase'], speed=actual['history_speed'], qpos=actual['target_qpos'])
        reference.update(phase=expected.history[0], speed=expected.history[1], qpos=expected.target_qpos)
