"""Independent scalar stopping trajectories and dense actuator-space solves.

Run the same feedback sequences through NKI and the trn2 compiler simulator.
"""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_target_shaping import reference as pd_target_shaping
from neuron_sim.actuation.pd.pd_target_shaping import reference as numpy_ref


def _check(actual, reference):
    reference = np.asarray(reference, dtype=np.float64)
    assert actual.shape == reference.shape
    ratio = np.abs(actual - reference) / ((np.abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
    assert np.all(ratio <= 1)
    return ratio.max()


def _single(dtype, **changes):
    inputs = dict(inertia=np.ones((1, 1, 1), dtype), actuator_moment=[[[1]]],
                  actuator_length=0, actuator_velocity=0, command=10, previous_length=0,
                  previous_velocity=0, kp=2, kd=1, timestep=0.5, velocity_min=-1,
                  velocity_max=2, acceleration_min=-2, acceleration_max=3)
    return pd_target_shaping.step(**(inputs | changes))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('goal,velocity,expected', [
    (10, 0, 1.5), (10, 1.5, 2), (-10, -0.5, -1), (-10, 2, 1),
    (0, 0.5, 0), (0.125, 0, 0.25), (-0.25, 0, -0.5), (0.125, 2, 1),
])
def test_reachable_interval(dtype, goal, velocity, expected):
    result = _single(dtype, command=goal, previous_velocity=velocity)
    np.testing.assert_array_equal(result.target_velocity, [[expected]])
    np.testing.assert_array_equal(result.target_length, [[expected / 2]])
    _check(result.actuator_force, [[expected]])
    _check(result.delta_qvel, [[expected / 2]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_brake_before_arrival_and_stop(dtype):
    position, velocity = 0, 0
    for length, speed in [(0.75, 1.5), (1, 0.5), (1, 0), (1, 0)]:
        result = _single(dtype, command=1, previous_length=position, previous_velocity=velocity)
        position, velocity = result.history
        np.testing.assert_array_equal(position, [[length]])
        np.testing.assert_array_equal(velocity, [[speed]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_force_limit_does_not_limit_history(dtype):
    result = _single(dtype, force_max=0.25)
    np.testing.assert_array_equal(result.actuator_force, [[0.25]])
    np.testing.assert_array_equal(result.delta_qvel, [[0.125]])
    result.target_length.fill(0)
    result.target_velocity.fill(0)
    position, velocity = result.history
    following = _single(dtype, previous_length=position, previous_velocity=velocity, command=-10)
    np.testing.assert_array_equal(following.target_length, [[1]])
    np.testing.assert_array_equal(following.target_velocity, [[0.5]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reset_and_disabled(dtype):
    result = _single(dtype, actuator_moment=[[[1], [1], [-1]]], actuator_length=[2, 3, 4],
                     previous_length=[np.nan, 1, 0], previous_velocity=[np.nan, -1, 0],
                     reset=[True, True, False], enabled=[True, False, True], force_min=1)
    np.testing.assert_array_equal(result.target_length, [[2, 1, 0.75]])
    np.testing.assert_array_equal(result.target_velocity, [[0, -1, 1.5]])
    assert result.actuator_force[0, 1] == 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('limits', [dict(velocity_max=0), dict(acceleration_max=0)])
def test_locked_direction(dtype, limits):
    result = _single(dtype, **limits)
    for value in result[:5]:
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('invalid', [dict(timestep=0), dict(acceleration_min=1), dict(velocity_max=-1),
                                     dict(previous_velocity=3), dict(command=np.nan)])
def test_invalid_input(dtype, invalid):
    with pytest.raises(ValueError):
        _single(dtype, **invalid)


def _scalar(position, velocity, goal, dt, vmin, vmax, amin, amax):
    remaining = abs(goal - position) / dt
    decrement = (-amin if goal > position else amax) * dt
    count = 1
    while decrement > 0 and remaining > count * decrement:
        remaining -= count * decrement
        count += 1
    speed = (count - 1) * decrement + remaining / count
    desired = speed if goal > position else -speed
    velocity += min(amax * dt, max(amin * dt, desired - velocity))
    velocity = min(vmax, max(vmin, velocity))
    return position + dt * velocity, velocity


def _dense(mass, moment, length, velocity, position, speed, kp, kd, dt, external, lower, upper):
    compliance = moment @ np.linalg.solve(mass, moment.T)
    free_velocity = velocity + dt * moment @ np.linalg.solve(mass, external)
    system = np.eye(len(kp)) + dt * np.diag(kd + dt * kp) @ compliance
    rhs = kp * (position - length - dt * free_velocity) + kd * (speed - free_velocity)
    force = np.clip(np.linalg.solve(system, rhs), lower, upper)
    load = moment.T @ force
    return force, load, dt * np.linalg.solve(mass, load + external)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_multistep(dtype, nenv):
    rng = np.random.default_rng(44)
    mass = np.tile(np.array([[2, 0.5], [0.5, 3]], dtype), (nenv, 1, 1))
    moment = np.tile(np.array([[1, -0.5], [-1, 1], [0.5, 1]], dtype), (nenv, 1, 1))
    moment[:, 0, 0] += np.arange(nenv, dtype=dtype) / 256
    dt = rng.choice([0.125, 0.25], nenv).astype(dtype)
    external = rng.uniform(-1, 1, (nenv, 2)).astype(dtype)
    length = rng.uniform(-0.25, 0.25, (nenv, 3)).astype(dtype)
    velocity = rng.uniform(-0.5, 0.5, length.shape).astype(dtype)
    history = (np.zeros_like(length), np.zeros_like(length))
    position, speed = (value.astype(float) for value in history)
    kp, kd = np.array([3, 2, 1.5]), np.array([0.5, 1, 0.25])
    lower, upper = [-0.5, -4, -3], [0.25, 4, 3]
    bounds = np.array([[-1, -2, -0.75], [2, 1, 1.5], [-2, -3, -1], [4, 2, 3]], dtype)
    peak = 0.0
    for index, goal in enumerate([4, 4, 4, -3, -3, -3, -3, 0.125, 0.125, 0.125]):
        command = np.tile(np.array([goal, -goal, goal / 2], dtype), (nenv, 1))
        reset = (np.arange(nenv)[:, None] % 3 == 0) & (np.arange(3) == 1) & (index == 4)
        original = [value.copy() for value in history]
        result = pd_target_shaping.step(mass, moment, length, velocity, command, *history, kp, kd, dt,
                                        *bounds, reset=reset, force_min=lower, force_max=upper, qfrc_applied=external)
        responses = []
        for row in range(nenv):
            for axis in range(3):
                slot = row, axis
                if reset[slot]:
                    position[slot], speed[slot] = length[slot], 0
                else:
                    position[slot], speed[slot] = _scalar(
                        position[slot], speed[slot], float(command[slot]), float(dt[row]),
                        *bounds[:, axis].astype(float),
                    )
            responses.append(_dense(mass[row].astype(float), moment[row].astype(float), length[row].astype(float),
                                    velocity[row].astype(float), position[row], speed[row], kp, kd, float(dt[row]),
                                    external[row].astype(float), lower, upper))
        expected = (position, speed, *map(np.stack, zip(*responses, strict=True)))
        for actual, reference in zip(result[:5], expected, strict=True):
            assert actual.dtype == dtype
            peak = max(peak, _check(actual, reference))
        for old, saved, new, target in zip(history, original, result.history, result[:2], strict=True):
            np.testing.assert_array_equal(old, saved)
            np.testing.assert_array_equal(new, target, strict=True)
            assert not np.shares_memory(new, target)
        history = result.history
        velocity += (moment @ result.delta_qvel[..., None])[..., 0]
        length += dt[:, None] * velocity


@pytest.fixture(params=(pytest.param("level1", marks=pytest.mark.simulator),
                        pytest.param("level2", marks=pytest.mark.compiled)))
def launch(request, tmp_path):
    import nki

    if request.param == "level1":
        def simulate(kernel, data):
            with patch.object(nki, "simulate", wraps=nki.simulate) as simulator:
                result = kernel.simulate(data)
            assert simulator.call_count == (data.nenv + 127) // 128
            return result
        return simulate

    from tests.support import compiled as compiled_support

    launches = count()

    def compiled(kernel, data):
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, arrays = compiled_support.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                         simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            batches.append(arrays)
        assert len(batches) == (data.nenv + 127) // 128
        outputs = {}
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            outputs[name] = np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
        return data.replace(**outputs)

    return compiled


def _compare(launch, kernel, inputs, reference_history):
    from neuron_sim.actuation.pd.pd_target_shaping import kernel as device

    reference = numpy_ref.step(**(inputs | dict(previous_length=reference_history[0],
                                                previous_velocity=reference_history[1])))
    saved = [np.copy(inputs[name]) for name in ("previous_length", "previous_velocity")]
    with patch.object(numpy_ref, "step", side_effect=AssertionError("host fallback")), \
            patch.object(numpy_ref.transmission_pd, "step", side_effect=AssertionError("host feedback")):
        data = device.bind(**inputs)
        result = launch(kernel, data)
    assert not result.failed.any()
    errors = []
    for name, expected in zip(kernel.writes[:-1], (*reference[:5], *reference.history), strict=True):
        actual = getattr(result, name)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
        diff = np.abs(actual.astype(np.float64) - expected)
        ratio = diff / (16 * np.finfo(np.float32).eps * (np.abs(expected.astype(np.float64)) + 1))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        errors.append((float(diff.max()), float(ratio.max())))
    absolute, peak = map(max, zip(*errors, strict=True))
    disabled = ~data.enabled
    restart = data.enabled & data.reset
    np.testing.assert_array_equal(result.actuator_force[disabled], 0)
    np.testing.assert_array_equal(result.target_length[restart], data.actuator_length[restart])
    np.testing.assert_array_equal(result.target_velocity[restart], 0)
    for index, field in enumerate(("length", "velocity")):
        history = getattr(result, "history_" + field)
        target = getattr(result, "target_" + field)
        old = getattr(data, "previous_" + field)
        np.testing.assert_array_equal(inputs["previous_" + field], saved[index])
        np.testing.assert_array_equal(history, target, strict=True)
        np.testing.assert_array_equal(history[disabled], old[disabled])
        assert not np.shares_memory(history, target) and not np.shares_memory(history, old)
    return result, reference.history


@pytest.mark.simulator
@pytest.mark.parametrize("scenario", ["brake", "reverse", "locked"])
def test_scalar(launch, scenario):
    from neuron_sim.actuation.pd.pd_target_shaping import kernel as device

    inputs = dict(inertia=np.ones((1, 1, 1), np.float32), actuator_moment=[[[1]]], actuator_length=0,
                  actuator_velocity=0, previous_length=0, previous_velocity=0, kp=2, kd=1, timestep=0.5,
                  velocity_min=-1, velocity_max=2, acceleration_min=-2, acceleration_max=3)
    if scenario == "brake":
        frames = [(1, 0.75, 1.5), (1, 1, 0.5), (1, 1, 0)]
    elif scenario == "reverse":
        inputs.update(force_max=0.25)
        frames = [(10, 0.75, 1.5), (-10, 1, 0.5), (-10, 0.75, -0.5)]
    else:
        inputs.update(acceleration_min=0, velocity_max=0.75)
        frames = [(10, 0.375, 0.75), (-10, 0.75, 0.75)]
    kernel = device.build(nv=1, nu=1)
    reference = (0, 0)
    for command, position, speed in frames:
        inputs.update(command=command)
        result, reference = _compare(launch, kernel, inputs, reference)
        np.testing.assert_array_equal(result.history_length, [[position]])
        np.testing.assert_array_equal(result.history_velocity, [[speed]])
        if scenario == "reverse" and command > 0:
            np.testing.assert_array_equal(result.actuator_force, [[0.25]])
            assert result.delta_qvel.item() == 0.125
        result.target_length.fill(np.nan)
        result.target_velocity.fill(np.nan)
        inputs.update(previous_length=result.history_length, previous_velocity=result.history_velocity)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_coupled(launch, nenv):
    from neuron_sim.actuation.pd.pd_target_shaping import kernel as device

    rng = np.random.default_rng(144)
    mass = np.tile(np.array([[2, 0.375], [0.375, 3]], np.float32), (nenv, 1, 1))
    moment = np.tile(np.array([[1, -0.5], [-1, 1], [0.5, 1]], np.float32), (nenv, 1, 1))
    moment[:, 0, 0] += np.arange(nenv) / 256
    dt = np.linspace(0.125, 0.25, nenv, dtype=np.float32)
    length = rng.uniform(-0.25, 0.25, (nenv, 3)).astype(np.float32)
    velocity = rng.uniform(-0.5, 0.5, length.shape).astype(np.float32)
    history = reference = (np.zeros_like(length), np.zeros_like(velocity))
    external = rng.uniform(-1, 1, (nenv, 2)).astype(np.float32)
    kernel = device.build(nv=2, nu=3)
    for frame, goal in enumerate((4, -3, -3)):
        reset = np.zeros_like(length, bool)
        enabled = np.ones_like(reset)
        if frame == 1:
            reset[-1, 1:] = True
            enabled[-1, 2] = False
        inputs = dict(inertia=mass, actuator_moment=moment, actuator_length=length, actuator_velocity=velocity,
                      command=[goal, -goal, goal / 2], previous_length=history[0], previous_velocity=history[1],
                      kp=[3, 2, 1.5], kd=[0.5, 1, 0.25], timestep=dt if frame != 1 else dt[::-1],
                      velocity_min=[-1, -2, -0.75], velocity_max=[0.625 if frame == 0 else 1, 1, 1.5],
                      acceleration_min=[-2 if frame == 0 else -4, -3, -1], acceleration_max=[4, 2, 3],
                      reset=reset, enabled=enabled, force_min=[-0.5, -4, 0.125 if frame == 1 else -3],
                      force_max=[0.25 if frame == 0 else 1, 4, 3], qfrc_applied=external)
        result, reference = _compare(launch, kernel, inputs, reference)
        history = result.history_length, result.history_velocity
        if frame == 0 and nenv > 1:
            assert history[1][-1, 0] == 0.625
        if frame == 1:
            assert history[1][-1, 0] == min(4 * dt[-1], 0.625) - 4 * dt[0]
            assert history[1][-1, 2] != 0
            assert np.all(history[1][:-1, 1] != 0)
        velocity = velocity + (moment @ result.delta_qvel[..., None])[..., 0]
        length = length + inputs["timestep"][:, None] * velocity


@pytest.mark.simulator
def test_isolated_restart(launch):
    from neuron_sim.actuation.pd.pd_target_shaping import kernel as device

    kernel = device.build(nv=1, nu=2)
    history = reference = (np.zeros((7, 2), np.float32), np.zeros((7, 2), np.float32))
    reset = np.zeros((7, 2), bool)
    for frame in range(3):
        reset[3, 0] = frame == 1
        inputs = dict(inertia=np.ones((7, 1, 1), np.float32), actuator_moment=np.tile([[[1], [-0.5]]], (7, 1, 1)),
                      actuator_length=[-0.25, 0.25], actuator_velocity=0, command=[1.1, -1.1],
                      previous_length=history[0], previous_velocity=history[1], kp=2, kd=1, timestep=0.25,
                      velocity_min=-4, velocity_max=4, acceleration_min=[-2, -12], acceleration_max=[12, 2],
                      reset=reset)
        result, reference = _compare(launch, kernel, inputs, reference)
        history = result.history_length, result.history_velocity
        for values in history:
            np.testing.assert_array_equal(values[:, 1], values[0, 1])
            np.testing.assert_array_equal(values[[1, 2, 4, 5, 6], 0], values[0, 0])
        if frame:
            assert history[0][3, 0] != history[0][0, 0]
            assert result.actuator_force[3, 1] != result.actuator_force[0, 1]
