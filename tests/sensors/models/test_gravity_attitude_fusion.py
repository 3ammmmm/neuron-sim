"""Closed-form attitude, tilt feedback and gyro history checks.

Compare independent recurrent histories on NKI and compiled trn2.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.models.gravity_attitude_fusion.reference import gravity_attitude_fusion
from neuron_sim.sensors.models.gravity_attitude_fusion.reference import gravity_attitude_fusion as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, reference):
    reference = np.asarray(reference, dtype=float)
    assert actual.shape == reference.shape
    ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(reference)))
    assert ratio.max() <= 1, ratio.max()


def _reference_frame(dtype, count=1):
    return dict(quat=np.tile(np.array([1, 0, 0, 0], dtype), (count, 1)), bias=np.zeros((count, 3), dtype),
                gyro=np.zeros((count, 3), dtype), specific_force=np.tile(np.array([0, 0, 8], dtype), (count, 1)),
                gravity=np.tile(np.array([0, 0, -8], dtype), (count, 1)), dt=dtype(0.125))


def _yaw_roll(yaw, roll):
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return [cy * cr, cy * sr, sy * sr, sy * cr]


def test_static_tilt_keeps_heading(dtype):
    data = _reference_frame(dtype, 3)
    headings = [0, 1.4, -2.7]
    data['quat'][:] = [_yaw_roll(yaw, 0.6) for yaw in headings]
    result = gravity_attitude_fusion(**data, ki=0.5)
    error = math.sin(0.6)
    _reference_check(result.innovation, [[-error, 0, 0]] * 3)
    _reference_check(result.quat, [_yaw_roll(yaw, 0.6 - error / 4) for yaw in headings])
    _reference_check(result.bias, [[error / 16, 0, 0]] * 3)
    assert result.gravity_used.all() and result.gyro_used.all()


def test_pure_yaw_unobservable(dtype):
    data = _reference_frame(dtype, 3)
    data['quat'][:] = _yaw_roll(2.9, 0)
    data['bias'][:, 2] = 0.25
    data['gyro'][:, 2] = [0.25, 4.25, -1.75]
    result = gravity_attitude_fusion(**data)
    _reference_check(result.quat, [_yaw_roll(angle, 0) for angle in (2.9, 3.4, 2.65)])
    np.testing.assert_array_equal(result.innovation, 0)
    np.testing.assert_array_equal(result.bias, data['bias'])
    np.testing.assert_array_equal(result.quat[0], data['quat'][0])
    assert result.gravity_used.all()


def test_heading_about_world_x(dtype):
    data = _reference_frame(dtype)
    data['gravity'][0] = [-8, 0, 0]
    data['specific_force'][0] = [8, 0, 0]
    data['quat'][0] = _yaw_roll(0, -1.5)
    data['bias'][0, 0] = -0.5
    data['gyro'][0, 0] = 1.5
    result = gravity_attitude_fusion(**data)
    _reference_check(result.quat, [_yaw_roll(0, -1.25)])
    np.testing.assert_array_equal(result.bias, data['bias'])
    np.testing.assert_array_equal(result.innovation, 0)
    assert result.gravity_used[0]


def test_body_rate_and_sign_continuity(dtype):
    data = _reference_frame(dtype, 2)
    data['quat'][:] = [[0, 0, 1, 0], [0, 0, -1, 0]]
    data['specific_force'][:] = 0
    data['gyro'][:] = [2, -3, 6]
    result = gravity_attitude_fusion(**data, kp=7, ki=3)
    factor = math.sin(7 / 16) / 7
    expected = np.array([3 * factor, 6 * factor, math.cos(7 / 16), -2 * factor])
    _reference_check(result.quat, [expected, -expected])
    assert not result.gravity_used.any()
    np.testing.assert_array_equal(result.bias, 0)
    np.testing.assert_array_equal(result.innovation, 0)


def test_large_step_nearest_sign(dtype):
    data = _reference_frame(dtype)
    data['gyro'][0, 2] = 32
    result = gravity_attitude_fusion(**data)
    _reference_check(result.quat, [-np.array(_yaw_roll(4, 0))])
    assert result.quat[0, 0] > 0


def test_force_confidence(dtype):
    data = _reference_frame(dtype, 7)
    data['specific_force'][:] = 0
    data['specific_force'][:, 1] = [0, 2, 6, 8, 9, 11, 16]
    result = gravity_attitude_fusion(**data, ki=1)
    weights = np.array([0, 0, 0.5, 1, 0.75, 0.25, 0])
    np.testing.assert_array_equal(result.weight, weights)
    np.testing.assert_array_equal(result.gravity_used, weights > 0)
    _reference_check(result.quat, [_yaw_roll(0, weight / 4) for weight in weights])
    _reference_check(result.bias, [[-weight / 8, 0, 0] for weight in weights])
    np.testing.assert_array_equal(result.innovation, [[int(weight > 0), 0, 0] for weight in weights])


def test_bias_history(dtype):
    data = _reference_frame(dtype)
    data['gyro'][0] = [0.25, 0, 0]
    for _ in range(80):
        roll = 2 * math.atan2(float(data['quat'][0, 1]), float(data['quat'][0, 0]))
        previous = float(data['bias'][0, 0])
        predicted = roll + (0.25 - previous) / 8
        error = math.sin(predicted)
        result = gravity_attitude_fusion(**data, kp=2, ki=1)
        _reference_check(result.bias, [[previous + error / 8, 0, 0]])
        _reference_check(result.quat, [_yaw_roll(0, predicted - error / 4)])
        data.update(quat=result.quat, bias=result.bias)
    assert 0 < 0.25 - result.bias[0, 0] < 0.25 / 100


def test_oblique_gravity_and_bias_limit(dtype):
    data = _reference_frame(dtype)
    data['gravity'][0] = [-3, -4, 0]
    data['specific_force'][0] = [0, 0, 5]
    data['bias'][0] = data['gyro'][0] = [0.375, 0, 0]
    result = gravity_attitude_fusion(**data, ki=8, bias_limit=0.5)
    _reference_check(result.innovation, [[-0.8, 0.6, 0]])
    _reference_check(result.bias, [[0.5, -0.09375, 0]])
    assert result.bias[0, 0] == 0.5
    _reference_check(result.quat, [[math.cos(0.125), -0.8 * math.sin(0.125), 0.6 * math.sin(0.125), 0]])


def test_missing_and_zero_dt(dtype):
    data = _reference_frame(dtype, 7)
    data['gyro'][:, 2] = 2
    data['gyro'][0, 0] = np.nan
    data['specific_force'][:] = [0, 8, 0]
    data['specific_force'][2, 1] = np.inf
    data['gravity'][3] = 0
    data['gravity'][4, 2] = np.nan
    data['dt'] = np.array([0.125] * 6 + [0], dtype)
    with np.errstate(all='raise'):
        result = gravity_attitude_fusion(**data, gyro_valid=[True, False, True, True, True, False, True],
                                         force_valid=[True, True, True, True, True, False, True])
    np.testing.assert_array_equal(result.gyro_used, [False, False, True, True, True, False, False])
    np.testing.assert_array_equal(result.gravity_used, [True, True, False, False, False, False, False])
    np.testing.assert_array_equal(result.bias, 0)
    np.testing.assert_array_equal(result.quat[5:], data['quat'][5:])
    _reference_check(result.quat[:5], [_yaw_roll(0, 0.25)] * 2 + [_yaw_roll(0.25, 0)] * 3)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_local_reset_and_batch(dtype, count):
    data = _reference_frame(dtype, count)
    rows = np.arange(count)
    reset = rows % 5 == 3
    data['quat'][:] = _yaw_roll(1.25, 0)
    data['bias'][:, 0] = (rows % 7 - 3) / 16
    data['gyro'][:, 0] = (rows - 50) / 32
    data['dt'] = ((1 + rows % 11) / 64).astype(dtype)
    data['quat'][reset] = np.nan
    data['bias'][reset] = np.nan
    for value in data.values():
        value.flags.writeable = False
    result = gravity_attitude_fusion(**data, reset=reset, ki=0.5)
    for field in result[:4]:
        assert field.dtype == dtype
    for flag in result[4:]:
        assert flag.dtype == bool and flag.shape == (count,) and flag.all()
    np.testing.assert_array_equal(result.weight, 1)
    for row in rows:
        yaw = 0 if reset[row] else 1.25
        bias = 0 if reset[row] else float(data['bias'][row, 0])
        dt = float(data['dt'][row])
        roll = (float(data['gyro'][row, 0]) - bias) * dt
        error = math.sin(roll)
        _reference_check(result.innovation[row], [-error, 0, 0])
        _reference_check(result.bias[row], [bias + 0.5 * dt * error, 0, 0])
        _reference_check(result.quat[row], _yaw_roll(yaw, roll - 2 * dt * error))


@pytest.mark.parametrize('invalid', [dict(dt=-1), dict(dt=np.inf), dict(reset=[1]), dict(ki=-1), dict(kp=np.nan)])
def test_invalid_inputs(dtype, invalid):
    with pytest.raises(ValueError):
        gravity_attitude_fusion(**(_reference_frame(dtype) | invalid))


def _compiled(kernel, data, folder):
    from tests.support import compiled

    chunks = {name: [] for name in kernel.writes}
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            assert output.shape == (128, kernel.G, 1, host.shape[-1] if host.ndim == 2 else 1)
            assert output.dtype == (np.int32 if host.dtype == bool else np.float32)
            if host.dtype == bool:
                assert np.isin(output, (0, 1)).all()
            chunks[name].append(output.reshape(-1, *host.shape[1:]).astype(host.dtype, copy=False))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def _kernel_frame(case, count, frame):
    def batch(row):
        return np.tile(np.array(row, np.float32), (count, 1))

    rows = np.arange(count)
    quat = batch([1, 0, 0, 0])
    bias = batch([0, 0, 0])
    gyro = batch([0, 0, 0])
    force = batch([0, 0, 8])
    gravity = -force.copy()
    options = dict(dt=.125)
    if case == "yaw":
        quat[:] = [-.8, 0, 0, -.6]
        gyro[:, 2] = 2
    elif case == "freefall":
        force.fill(0)
        bias[:, 0] = .125
        gyro[:] = [.25, -.5, .75]
        gyro[-1, 1] = 32
    elif case == "acceleration":
        force.fill(0)
        force[:, 1] = [2, 4, 6, 8, 9, 11, 16]
    elif case == "missing":
        force[:] = [0, 8, 0]
        gyro[:, 2] = 1
        gyro[0, 1] = np.nan
        force[2, 0] = -np.inf
        gravity[3] = 0
        gravity[4, 2] = np.nan
        quat[6] = [2, 0, 0, 0]
        options.update(gyro_valid=~np.isin(rows, [1, 5]), force_valid=rows != 5,
                       dt=np.where(rows == 6, 0., .125).astype(np.float32))
    elif case == "limit":
        gravity[:] = [-3, -4, 0]
        force[:] = [0, 0, 5]
        bias[:, 0] = gyro[:, 0] = .375
        options.update(ki=8., bias_limit=.5)
    elif case == "history":
        gyro[:, 0] = .25
        force[:, 1] = frame - 1
        options.update(ki=1., kp=1.5)
    elif case == "reset":
        quat[:] = [.8, .6, 0, 0]
        bias[:, 1] = (rows % 7 - 3) / 16
        gyro[:, 0] = (rows - 50 + frame) / 32
        force[:, 0] = rows % 5 - 2
        options.update(reset=(rows + frame) % 5 == 4, dt=(rows % 6 + 1).astype(np.float32) / 64)
    else:
        raise AssertionError(case)
    return (quat, bias), dict(gyro=gyro, specific_force=force, gravity=gravity, **options)


def _kernel_check(actual, expected, previous, inputs):
    from neuron_sim.sensors.models.gravity_attitude_fusion import kernel as fusion

    for name, got, ref in zip(fusion.BINDING.writes, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if ref.dtype == bool:
            np.testing.assert_array_equal(got, ref)
            continue
        assert np.isfinite(got).all()
        error = np.abs(got.astype(np.float64) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(ref.astype(np.float64)) + 1))
        row = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        assert ratio.max() <= 1, (name, row, got[row], ref[row])
    rejected = ~expected.gravity_used
    np.testing.assert_array_equal(actual.innovation[rejected], 0)
    np.testing.assert_array_equal(actual.weight[rejected], 0)
    reset = inputs.get("reset", np.zeros_like(rejected))
    frozen = ~reset & ~expected.gyro_used & rejected
    np.testing.assert_array_equal(actual.quat[frozen], previous[0][frozen])
    held = ~reset & (~expected.gyro_used | rejected)
    np.testing.assert_array_equal(actual.bias[held], previous[1][held])
    limit = inputs.get("bias_limit", 1.)
    saturated = np.abs(expected.bias) == limit
    np.testing.assert_array_equal(actual.bias[saturated], expected.bias[saturated])


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case,count,frames", [
    ("yaw", 1, 1), ("freefall", 7, 1), ("acceleration", 7, 1), ("missing", 7, 1),
    ("limit", 1, 1), ("history", 7, 3), ("reset", 129, 3),
])
def test_fusion(level, case, count, frames, tmp_path, monkeypatch):
    from neuron_sim.sensors.models.gravity_attitude_fusion import kernel as fusion

    kernel = fusion.build()
    for frame in range(frames):
        initial, inputs = _kernel_frame(case, count, frame)
        if frame == 0:
            device_state = initial
            reference_state = tuple(value.copy() for value in initial)
        data = fusion.bind(*device_state, **inputs)
        output = kernel.simulate(data) if level == "nki" else _compiled(kernel, data, tmp_path / str(frame))
        actual = fusion.unpack(output)
        expected = reference(*reference_state, **inputs)
        _kernel_check(actual, expected, device_state, inputs)
        device_state = actual[:2]
        reference_state = expected[:2]
