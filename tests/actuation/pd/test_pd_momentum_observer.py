"""Independent momentum balances and end-state feedback equations.

Exercise the same state transitions on NKI and the compiled trn2 program.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_momentum_observer import reference as observer
from neuron_sim.actuation.pd.pd_momentum_observer import reference as numpy_ref


def _reference_check(actual, expected, dtype):
    for field, reference in zip(actual, expected, strict=True):
        assert field.dtype == dtype and field.shape == reference.shape
    reference = np.stack(expected).astype(float)
    ratio = np.abs(np.stack(actual) - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
    assert ratio.max() <= 1, ratio.max(axis=(1, 2))


def _scalar(dtype, velocity, **kwargs):
    return observer.step(np.array([[[2]]], dtype=dtype), 0, velocity, 0, 0, 0, 0, **kwargs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_actual_not_requested(dtype, sign):
    first = observer.step(np.array([[[2]]], dtype=dtype), 0, sign, 4 * sign, 0, 8, 1, 0.25, 0,
                          qfrc_applied=3, qfrc_bias=2, force_min=-2, force_max=2)
    assert sign * first.unlimited_force.item() > 2
    assert first.qfrc_actuator.item() == sign * 2
    velocity = sign + (2 * sign + 1) / 8
    second = _scalar(dtype, velocity, timestep=0.125, time_constant=0, history=first.history)
    np.testing.assert_array_equal(second.residual, 0)
    np.testing.assert_array_equal(second.history.estimate, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('disturbance', [-4, 0, 4])
def test_constant_disturbance(dtype, disturbance):
    history = None
    velocity = 0.5
    for frame in range(12):
        result = _scalar(dtype, velocity, timestep=0.25, time_constant=0.25, history=history,
                         compensation_limit=1.5, force_min=-1, force_max=1)
        estimate = disturbance * (1 - 0.5**frame)
        correction = np.clip(-estimate, -1.5, 1.5)
        actual = np.clip(correction, -1, 1)
        expected = [estimate, correction, correction, actual, actual / 2]
        _reference_check((result.history.estimate, *result[2:6]), np.array(expected)[:, None, None], dtype)
        velocity += (actual + disturbance) / 8
        history = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_unperturbed_implicit_pd(dtype):
    history = None
    for frame in range(5):
        velocity = frame / 4
        result = observer.step(np.array([[[2]]], dtype=dtype), 0, velocity, 1, 0, 4, 1, 0.25, 0.5,
                               history, force_max=1, qfrc_applied=1)
        acceleration = (5 - 2 * velocity) / 2.5
        request = 2 * acceleration - 1
        _reference_check(result[1:6], np.array([0, 0, request, 1, 1])[:, None, None], dtype)
        history = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_elapsed_interval_and_filter_bypass(dtype):
    first = _scalar(dtype, 1, timestep=0.125, time_constant=1, qfrc_applied=2)
    second = _scalar(dtype, 1.375, timestep=0.5, time_constant=0, history=first.history)
    assert second.residual.item() == 0.5
    assert second.history.estimate.item() == 4
    third = _scalar(dtype, 0.375, timestep=0.25, time_constant=1.5, history=second.history)
    assert third.history.estimate.item() == 3


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('switch', ['enabled', 'observing'])
def test_release_and_reclaim(dtype, switch):
    first = _scalar(dtype, 0, timestep=0.25, time_constant=0)
    loaded = _scalar(dtype, 1, timestep=0.25, time_constant=0, history=first.history)
    assert loaded.history.estimate.item() == 8
    off = observer.step(np.array([[[2]]], dtype=dtype), 0, 0, 1, 0, 4, 0, 0.25, 1,
                        loaded.history, force_min=1, **{switch: False})
    assert not off.history.valid.item()
    assert off.history.estimate.item() == off.history.prediction.item() == 0
    assert (off.qfrc_actuator.item() > 0) == (switch == 'observing')
    reclaimed = _scalar(dtype, -7, timestep=0.5, time_constant=1, history=off.history)
    assert reclaimed.history.valid.item() and reclaimed.history.prediction.item() == -14
    assert reclaimed.history.estimate.item() == reclaimed.residual.item() == 0


def _balance(mass, position, velocity, load, duration, drive, correction):
    identity = np.eye(2)
    stiffness = np.diag([3, 4] * drive)
    damping = np.diag([1, 2] * drive)
    system = np.block([[identity, -duration * identity, np.zeros((2, 2))],
                       [np.zeros((2, 2)), mass, -duration * identity],
                       [stiffness, damping, identity]])
    rhs = np.concatenate([position, mass @ velocity + duration * load,
                          stiffness @ [0.5, -0.25] + damping @ [-0.125, 0.25] + correction])
    request = np.linalg.solve(system, rhs)[4:]
    submitted = np.where(drive, np.clip(request, [-1, -2], [2, 1]), 0)
    return request, submitted, np.linalg.solve(mass, submitted + load)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_variable_batch_local_reset(dtype):
    count = 129
    rows = np.arange(count)
    mass = np.broadcast_to(np.array([[2, -0.5], [-0.5, 1.5]], dtype=dtype), (count, 2, 2)).copy()
    mass[:, 0, 0] += (rows % 5) / 8
    history = None
    previous = [None] * count
    for frame in range(9):
        phase = rows[:, None] + np.array([0, 3]) + frame
        position = ((phase % 11 - 5) / 8).astype(dtype)
        velocity = (((phase * 3) % 13 - 6) / 16).astype(dtype)
        applied = ((phase % 7 - 3) / 4).astype(dtype)
        duration = ((2 + (rows + frame) % 4) / 16).astype(dtype)
        drive = phase % 8 != 0
        observing = phase % 7 != 1
        reset = (frame == 5) & (rows % 3 == 1)
        result = observer.step(mass, position, velocity, [0.5, -0.25], [-0.125, 0.25], [3, 4], [1, 2],
                               duration, [0.5, 0.75], history, qfrc_applied=applied, qfrc_bias=[0.25, -0.5],
                               compensation_limit=[0.75, 1], force_min=[-1, -2], force_max=[2, 1],
                               enabled=drive, observing=observing, reset=reset)
        valid = drive & observing
        expected = np.empty((8, count, 2))
        for row in rows:
            matrix = mass[row].astype(float)
            momentum = matrix @ velocity[row]
            load = applied[row] - [0.25, -0.5]
            elapsed = float(duration[row])
            residual = np.zeros(2)
            estimate = np.zeros(2)
            if previous[row] is not None and not reset[row]:
                old_momentum, net_force, old_dt, old_estimate, owned = previous[row]
                for axis in np.flatnonzero(owned & valid[row]):
                    change = momentum[axis] - old_momentum[axis]
                    residual[axis] = change - old_dt * net_force[axis]
                    weight = old_dt / (old_dt + [0.5, 0.75][axis])
                    raw = change / old_dt - net_force[axis]
                    estimate[axis] = (1 - weight) * old_estimate[axis] + weight * raw
            correction = -np.clip(estimate, [-0.75, -1], [0.75, 1])
            request, actual, acceleration = _balance(matrix, position[row], velocity[row], load,
                                                     elapsed, drive[row], correction)
            prediction = np.where(valid[row], momentum + elapsed * (load + actual), 0)
            expected[:, row] = momentum, residual, correction, request, actual, acceleration, prediction, estimate
            previous[row] = momentum, load + actual, elapsed, estimate, valid[row]
        history = result.history
        _reference_check((*result[:6], history.prediction, history.estimate), expected, dtype)
        np.testing.assert_array_equal(history.timestep, duration[:, None], strict=True)
        np.testing.assert_array_equal(history.valid, valid, strict=True)
        np.testing.assert_array_equal(result.qfrc_actuator[~drive], 0)
        np.testing.assert_array_equal(history.estimate[~valid | reset[:, None]], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [dict(timestep=0), dict(time_constant=-1), dict(compensation_limit=-1)])
def test_invalid_parameters(dtype, invalid):
    with pytest.raises(ValueError):
        _scalar(dtype, 0, **({'timestep': 1, 'time_constant': 0} | invalid))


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
            host = getattr(data, name)
            assert output.shape == (128, kernel.G, host.shape[1], 1)
            assert output.dtype == (np.int32 if name == "valid" else np.float32)
            if name == "valid":
                assert np.isin(output, [0, 1]).all()
            chunks[name].append(output.reshape(-1, host.shape[1]).astype(host.dtype, copy=False))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def _inputs(case, count, axes, frame):
    env = np.arange(count)
    phase = env[:, None] + 3 * np.arange(axes) + frame
    inertia = np.full((count, axes, axes), -0.25, np.float32)
    diagonal = np.arange(axes)
    inertia[:, diagonal, diagonal] = 1.5 + phase % 7 / 8
    inputs = dict(inertia=inertia, qpos=(phase % 9 - 4) / 8, qvel=((phase * 3) % 13 - 6) / 16,
                  target_qpos=[0.75, -0.5, 0.25][:axes], target_qvel=(phase % 4 - 2) / 8,
                  kp=2 + phase % 5, kd=(phase % 3) / 2, timestep=((env + frame) % 4 + 2) / 16,
                  time_constant=(phase % 5 + 1) / 8, qfrc_applied=((phase * 5) % 11 - 5) / 7,
                  qfrc_bias=(phase % 3 - 1) / 5)
    if case != "initial":
        inputs.update(compensation_limit=0.5 + phase % 4 / 8, force_min=-1.25, force_max=0.875)
    if case == "instant":
        inputs.update(time_constant=0, kp=0, kd=0, compensation_limit=np.inf)
    if case == "release":
        inputs.update(enabled=phase % 4 != 0, observing=phase % 5 != 1,
                      force_min=np.where(phase % 4 == 0, 0.25, -1.25))
    if case == "reset":
        inputs.update(reset=(frame == 1) & (env % 3 == 2))
    return inputs


def _kernel_check(actual, expected, inputs):
    from neuron_sim.actuation.pd.pd_momentum_observer import kernel as observer

    worst = (0., "", 0, 0.)
    for name, got, ref in zip(observer.BINDING.writes, (*actual[:-1], *actual.history),
                              (*expected[:-1], *expected.history), strict=True):
        assert got.dtype == ref.dtype and got.shape == ref.shape
        if name in ("valid", "next_timestep"):
            np.testing.assert_array_equal(got, ref, strict=True)
            continue
        assert got.dtype == np.float32 and np.isfinite(got).all()
        error = np.abs(got.astype(np.float64) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(ref.astype(np.float64))))
        row, axis = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, row, axis, got[row, axis], ref[row, axis], ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(row), float(error.max())))
    for name, limit in (("qfrc_actuator", "force_min"), ("qfrc_actuator", "force_max"),
                        ("compensation", "compensation_limit")):
        if limit in inputs:
            ref = getattr(expected, name)
            clipped = np.abs(ref) == inputs[limit] if name == "compensation" else ref == inputs[limit]
            np.testing.assert_array_equal(getattr(actual, name)[clipped], ref[clipped])
    invalid = ~expected.history.valid
    for field in (actual.history.prediction, actual.history.estimate, actual.residual, actual.compensation):
        np.testing.assert_array_equal(field[invalid], 0)
    if "enabled" in inputs:
        np.testing.assert_array_equal(actual.qfrc_actuator[~inputs["enabled"]], 0)
    return worst


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case,count,axes,frames", [
    ("initial", 1, 1, 1), ("load", 7, 3, 2), ("instant", 7, 1, 2),
    ("release", 7, 2, 3), ("recurrence", 129, 2, 3), ("reset", 129, 2, 3),
])
def test_observer(level, case, count, axes, frames, tmp_path):
    from neuron_sim.actuation.pd.pd_momentum_observer import kernel as observer

    kernel = observer.build(nv=axes)
    actual_history = expected_history = None
    for frame in range(frames):
        inputs = _inputs(case, count, axes, frame)
        data = observer.bind(**inputs, history=actual_history)
        result = kernel.simulate(data) if level == "nki" else _compiled(kernel, data, tmp_path / str(frame))
        actual = observer.unpack(result)
        expected = numpy_ref.step(**inputs, history=expected_history)
        _kernel_check(actual, expected, inputs)
        if frame == 0:
            np.testing.assert_array_equal(actual.residual, 0)
            np.testing.assert_array_equal(actual.history.estimate, 0)
        if case == "reset" and frame == 1:
            np.testing.assert_array_equal(actual.residual[inputs["reset"]], 0)
            assert np.any(actual.residual[~inputs["reset"]])
        if case == "recurrence" and frame:
            assert np.any(actual.residual[-1])
            assert np.any(np.abs(actual.history.estimate) > inputs["compensation_limit"])
        actual_history, expected_history = actual.history, expected.history
