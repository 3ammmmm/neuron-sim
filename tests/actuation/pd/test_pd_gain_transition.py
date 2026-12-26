"""Independent end-velocity/force systems and switch-time histories.

Independent rollouts through the NKI simulator and the lowered trn2 program.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_gain_transition import reference as pd_gain_transition
from neuron_sim.actuation.pd.pd_gain_transition import reference as numpy_ref
from neuron_sim.types import Model, Option


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


def _dense(mass, position, velocity, target, speed, kp, kd, load, dt, bias, lower, upper, enabled):
    identity = np.eye(len(position))
    system = np.block([[mass, -dt * identity], [np.diag(kd + dt * kp), identity]])
    rhs = np.concatenate((mass @ velocity + dt * load, kp * (target - position) + kd * speed + bias))
    raw = np.linalg.solve(system, rhs)[len(position):]
    force = np.where(enabled, np.clip(raw, lower, upper), 0)
    acc = np.linalg.solve(mass, load + force)
    end = velocity + dt * acc
    return raw, force, acc, end, position + dt * end


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('limited', [False, True])
def test_sequence(dtype, nenv, limited):
    index = np.arange(nenv)
    mass = np.tile(np.array([[2, 0.5], [0.5, 1.5]], dtype=dtype), (nenv, 1, 1))
    mass[:, 0, 0] += index % 5 / 8
    dt = (1 + index % 3).astype(dtype) / 64
    duration = np.array([0.125, 0.078125])
    lower, upper = ([-0.5, -0.375], [0.625, 0.5]) if limited else (-np.inf, np.inf)
    speed = np.array([-0.125, 0.25])
    load = np.array([0.25, -0.125])
    position = np.column_stack((index % 9 / 64, -index % 7 / 32))
    velocity = np.tile([0.125, -0.25], (nenv, 1))
    qpos, qvel = position.astype(dtype), velocity.astype(dtype)
    delivered = np.zeros_like(position)
    anchor = np.zeros_like(position)
    expiry = np.zeros_like(position)
    clock = np.zeros(nenv)
    previous = {}
    history = None
    worst = 0
    for frame in range(14):
        target = np.array([0.5, -0.25]) if frame < 6 else np.array([-0.25, 0.5])
        kp = np.column_stack((np.where((index + frame // 3) % 2, 8, 2), np.full(nenv, 4)))
        kd = np.column_stack((np.full(nenv, 1), np.where((index + frame // 4) % 2, 2, 0.5)))
        enabled = np.column_stack(((index + frame) % 9 != 5, (index + frame) % 11 != 7))
        result = pd_gain_transition.step(mass, qpos, qvel, target, speed, kp, kd, load, dt, duration,
                                         history, enabled=enabled, force_min=lower, force_max=upper)
        bias = np.zeros_like(position)
        expected = np.empty((5, nenv, 2))
        for env in range(nenv):
            for axis in range(2):
                slot = env, axis
                gains = (kp[slot], kd[slot]) if enabled[slot] else None
                if gains is None:
                    expiry[slot] = 0
                elif frame and previous[slot] != gains:
                    anchor[slot] = (delivered[slot] - kp[slot] * (target[axis] - position[slot])
                                    - kd[slot] * (speed[axis] - velocity[slot]))
                    expiry[slot] = clock[env] + duration[axis]
                previous[slot] = gains
                if expiry[slot] > clock[env]:
                    bias[slot] = anchor[slot] * (expiry[slot] - clock[env]) / duration[axis]
            expected[:, env] = _dense(mass[env].astype(float), position[env], velocity[env], target, speed,
                                      kp[env] * enabled[env], kd[env] * enabled[env], load, float(dt[env]),
                                      bias[env], lower, upper, enabled[env])
        clock += dt
        left = np.maximum(expiry - clock[:, None], 0)
        history = result.history
        worst = max(worst, _reference_check(result.bias, bias, dtype), _reference_check(history.bias, anchor * left / duration, dtype))
        for actual, reference in zip(result[1:6], expected, strict=True):
            worst = max(worst, _reference_check(actual, reference, dtype))
        np.testing.assert_array_equal(history.remaining, left)
        np.testing.assert_array_equal(history.enabled, enabled, strict=True)
        np.testing.assert_array_equal(history.actuator_force, result.actuator_force, strict=True)
        for value in (result.bias, result.unlimited_force, result.actuator_force, history.bias):
            assert np.all(value[~enabled] == 0)
        _, delivered, _, velocity, position = expected
        qpos, qvel = result.qpos, result.qvel


@pytest.mark.parametrize('old,new', [(2, 32), (32, 2)])
def test_equilibrium_decay(dtype, old, new):
    mass = np.ones((1, 1, 1), dtype=dtype)
    history = None
    for gain, fraction in [(old, 0), (new, 1), (new, 0.75), (new, 0.5), (new, 0.25), (new, 0), (new, 0)]:
        offset = (old - new) * fraction
        force = gain + offset
        result = pd_gain_transition.step(mass, 0, 0, 1, 0, gain, 1, -force, 0.125, 0.5, history)
        assert result.bias.item() == offset
        assert result.actuator_force.item() == force
        assert result.qvel.item() == result.qpos.item() == 0
        history = result.history


@pytest.mark.parametrize('duration', [0, 0.0625, 0.1875])
def test_duration_and_interruption(dtype, duration):
    mass = np.ones((1, 1, 1), dtype=dtype)
    first = pd_gain_transition.step(mass, 0, 0, 1, 0, 16, 0, -2, 0.125, 1, force_max=2)
    assert first.unlimited_force.item() > 2
    second = pd_gain_transition.step(mass, 0, 0, 1, 0, 8, 0, -1, 0.125, duration, first.history, force_max=1)
    assert second.bias.item() == (-6 if duration else 0)
    assert second.history.remaining.item() == max(duration - 0.125, 0)
    assert second.history.bias.item() == (-2 if duration > 0.125 else 0)
    assert second.qvel.item() == 0
    third = pd_gain_transition.step(mass, 0, 0, 1, 0, 4, 0, -1, 0.125, 1, second.history)
    assert third.bias.item() == -3
    assert third.actuator_force.item() == 1


def test_zero_duration_cancels_active_bias(dtype):
    mass = np.ones((1, 1, 1), dtype=dtype)
    first = pd_gain_transition.step(mass, 0, 0, 1, 0, 2, 0, -2, 0.25, 1)
    active = pd_gain_transition.step(mass, 0, 0, 1, 0, 8, 0, -2, 0.25, 1, first.history)
    assert active.history.bias.item() == -4.5
    direct = pd_gain_transition.step(mass, 0, 0, 1, 0, 4, 1, 0, 0.25, 0, active.history)
    assert direct.bias.item() == direct.history.remaining.item() == 0
    _reference_check(direct.actuator_force, np.array([[8 / 3]]), dtype)
    _reference_check(direct.qvel, np.array([[2 / 3]]), dtype)


def test_disable_restart(dtype):
    mass = np.ones((1, 1, 1), dtype=dtype)
    first = pd_gain_transition.step(mass, 0, 0, 1, 0, 4, 0, -4, 0.25, 1)
    off = pd_gain_transition.step(mass, 0, 0, 1, 0, 4, 0, 2, 0.25, 1, first.history, enabled=False, force_min=3)
    assert off.actuator_force.item() == off.history.remaining.item() == 0
    assert off.qvel.item() == 0.5
    restart = pd_gain_transition.step(mass, off.qpos, off.qvel, 1, 0, 4, 0, 0, 0.25, 1, off.history)
    assert restart.bias.item() == -3.5
    _reference_check(restart.qvel, np.array([[0.4]]), dtype)
    _reference_check(restart.actuator_force, np.array([[-0.4]]), dtype)


@pytest.mark.parametrize('change', [dict(duration=-1), dict(kp=np.inf), dict(timestep=0),
                                    dict(force_min=2, force_max=1), dict(enabled=1)])
def test_invalid(dtype, change):
    params = dict(kp=1, kd=1, timestep=0.1, duration=1, qfrc_applied=0)
    with pytest.raises(ValueError):
        pd_gain_transition.step(np.ones((1, 1, 1), dtype=dtype), 0, 0, 1, 0, **(params | change))


def _compiled(kernel, data, folder):
    from tests.support import compiled

    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(kernel.writes, outputs, strict=True):
            field = getattr(data, name)
            assert output.shape == (128, 1, 1 if name == 'failed' else data.qpos.shape[1], 1)
            assert output.dtype == (np.int32 if field.dtype == bool else np.float32)
            if field.dtype == bool:
                assert np.isin(output, [0, 1]).all()
            chunks[name].append(output.reshape(128, *field.shape[1:]).astype(field.dtype, copy=False))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def _kernel_check(actual, expected):
    worst = 0.
    for state, reference in ((actual, expected), (actual.history, expected.history)):
        for name in state._fields:
            if name == 'history':
                continue
            value, target = getattr(state, name), getattr(reference, name)
            assert value.dtype == target.dtype and value.shape == target.shape
            if name in ('enabled', 'kp', 'kd', 'remaining'):
                np.testing.assert_array_equal(value, target, strict=True)
                continue
            assert value.dtype == np.float32 and np.isfinite(value).all()
            error = np.abs(value.astype(np.float64) - target)
            ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(np.float64))))
            assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
            worst = max(worst, ratio.max())
    disabled = ~expected.history.enabled
    for field in (actual.bias, actual.unlimited_force, actual.actuator_force, actual.history.bias):
        np.testing.assert_array_equal(field[disabled], 0)
    np.testing.assert_array_equal(actual.history.bias[expected.history.remaining == 0], 0)
    np.testing.assert_array_equal(actual.actuator_force, actual.history.actuator_force)
    assert not np.shares_memory(actual.actuator_force, actual.history.actuator_force)
    return worst


def _rollout(level, nenv, nv, limited, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.pd_gain_transition import kernel as pd

    model = Model(Option(), {'nv': nv}, {}, {}, np.float32)
    kernel = pd.build(model)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    env = np.arange(nenv)[:, None]
    axis = np.arange(nv)[None, :]
    mass = np.broadcast_to(np.eye(nv, dtype=np.float32) * 1.5 + .25, (nenv, nv, nv)).copy()
    mass[:, 0, 0] += np.arange(nenv) / 256
    pos = ((env % 11 - 5 + axis) / 64).astype(np.float32)
    vel = ((env % 7 - axis) / 32).astype(np.float32)
    dt = (1 + env[:, 0] % 3).astype(np.float32) / 64
    actual = expected = None
    worst = 0.
    for frame in range(7):
        kp = np.where(axis % 2, 2., (2., 6., 4., 4., 4., 4., 2.)[frame]) + env % 2
        kd = np.where(axis % 2, (1., 2., 2., 2., 2., .5, .5)[frame], .75)
        enabled = ~((frame == 3) & ((env + axis) % 3 == 1))
        if frame == 4:
            restart = (axis == 2) & ((env + axis) % 3 == 1)
            kp, kd = np.where(restart, 0., kp), np.where(restart, 0., kd)
        duration = (0., .15625, .0625, 0., .09375, .125, 0.)[frame] + (env % 2) * (frame == 1) / 64
        goal = np.where(axis % 2, -.5, .375) + (frame >= 4) / 8
        inputs = (goal, -.25, kp, kd, .125 - axis / 8, dt, duration)
        limits = dict(force_min=-.375, force_max=.5) if limited else {}
        if limited and frame == 3:
            limits = dict(force_min=.125, force_max=.375)
        options = dict(enabled=enabled, **limits)
        data = pd.bind(mass, pos if actual is None else actual.qpos, vel if actual is None else actual.qvel,
                       *inputs, history=None if actual is None else actual.history, **options)
        if level == 'nki':
            output, info = _conv.run_segment(model, data, pd.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('pd_gain_transition', 'kernel')
            assert info['instructions']['DMA'] == (len(kernel.reads) + len(kernel.writes)) * ((nenv + 127) // 128)
        else:
            output = _compiled(kernel, data, tmp_path / str(frame))
        actual = pd.result(output)
        expected = numpy_ref.step(mass, pos if expected is None else expected.qpos,
                                  vel if expected is None else expected.qvel,
                                  *inputs, history=None if expected is None else expected.history, **options)
        worst = max(worst, _kernel_check(actual, expected))
        if limited:
            clipped = expected.unlimited_force != expected.actuator_force
            np.testing.assert_array_equal(actual.actuator_force[clipped], expected.actuator_force[clipped])
        if frame in (0, 6):
            np.testing.assert_array_equal(actual.bias[:, 0], 0)
        if frame in (1, 2):
            assert actual.bias[-1, 0] != 0
        if frame == 5:
            np.testing.assert_array_equal(actual.history.remaining[0, 0], 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize(('nv', 'limited'), [(1, True), (2, False), (3, False), (3, True)])
def test_transition(level, nenv, nv, limited, tmp_path):
    _rollout(level, nenv, nv, limited, tmp_path)
