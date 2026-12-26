"""Hand-computed travel budgets and independent end-velocity equations.

Compare the complete standalone device step with the reference at both levels.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_stopping_envelope import reference as envelope
from neuron_sim.actuation.pd.pd_stopping_envelope import reference as numpy_ref


def _reference_check(result, expected, dtype):
    peak = 0.0
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        assert actual.shape == reference.shape
        if name in ('limited', 'infeasible'):
            assert actual.dtype == np.bool_
            np.testing.assert_array_equal(actual, reference)
            continue
        assert actual.dtype == dtype
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(actual[~finite], reference[~finite])
        error = np.abs(actual[finite].astype(float) - reference[finite])
        ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(reference[finite])))
        assert np.all(ratio <= 1), (name, ratio.max())
        peak = max(peak, ratio.max(initial=0))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('position,speed,command,cap,target', [
    (0, 0, 0.75, 2, 0.75),
    (0.75, 0.5, 2, math.sqrt(0.75), math.sqrt(0.75)),
    (0.75, -0.5, 2, 1, 1),
    (0.875, 1, 2, 0, 0),
    (0.875, 1, -1.25, 0, -1.25),
    (1.125, 0.25, 1, 0, 0),
    (1.125, -0.5, -1, 0, -1),
    (1, 0, 1, 0, 0),
])
def test_direction(dtype, side, position, speed, command, cap, target):
    result = envelope.step(np.array([[[2]]], dtype), side * position, side * speed, side * 0.5,
                           side * command, 8, 3, side * 0.25, 0.125, -1, 1, 2, 2,
                           force_min=-3, force_max=3)
    approach = speed**2 / 4 if speed > 0 else 0
    retreat = speed**2 / 4 if speed < 0 else 0
    opposite = math.sqrt(4 * (1 + position - retreat))
    bounds = (retreat, approach, -opposite, cap) if side > 0 else (approach, retreat, -cap, opposite)
    end = (16 * speed + 8 * (0.5 - position) + 3 * target + 0.25) / 20
    force = min(3, max(-3, 8 * (0.5 - position) + 3 * target - 4 * end))
    actual = speed + (force + 0.25) / 16
    expected = (*bounds, side * 0.5, side * target, command != target, False, side * force, side * actual)
    _reference_check(result, np.array(expected)[:, None, None], dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('vmin,vmax,low,high,conflict', [
    (-3, -2.5, -2, -2, True),
    (1.5, 3, 1, 1, True),
    (-0.75, 0.5, -0.75, 0.5, False),
    (-3, 0.75, -2, 0.75, False),
])
def test_interval_priority(dtype, vmin, vmax, low, high, conflict):
    result = envelope.step(np.array([[[1]]], dtype), 0, 0, 2, 4, 4, 2, 0, 0.25, -1, 1, 2, 0.5,
                           velocity_min=vmin, velocity_max=vmax)
    force = (4 + 2 * high) / 1.75
    expected = (0, 0, low, high, 1, high, True, conflict, force, force / 4)
    _reference_check(result, np.array(expected)[:, None, None], dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_position_only_and_passive_axis(dtype):
    result = envelope.step(np.array([[[2, 1], [1, 2]]], dtype), 0, 0, [2, 0], [-0.5, 0.5], 4, 2,
                           [0, 1], 0.25, -1, 1, [2, 0], [0, 2], enabled=[True, False], force_min=[0, 1])
    force = 13 / 6
    expected = [[0, 0], [0, 0], [-2, 0], [0, 2], [1, 0], [-0.5, 0.5], [True, False], [False, False],
                [force, 0], [(2 * force - 1) / 12, (2 - force) / 12]]
    _reference_check(result, np.array(expected)[:, None, :], dtype)
    assert result.actuator_force[0, 1] == 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_zero_braking_and_no_response(dtype):
    result = envelope.step(np.zeros((1, 3, 3), dtype), 0, [-1, 0, 1], 0, 2, 4, 3, 7, 0.25,
                           -1, 1, 0, 0, force_min=1, no_response=True)
    expected = [[np.inf, 0, 0], [0, 0, np.inf], [0]*3, [0]*3, [0]*3, [0]*3,
                [True]*3, [False]*3, [0]*3, [-1, 0, 1]]
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, [reference])


def _reference(position, speed, mass, dt, fixed):
    stop_low, stop_high, low, high = [], [], [], []
    for coord, rate, down, up in zip(position, speed, [1, 2, 3], [2, 1, 1], strict=True):
        negative = rate**2 if rate < 0 else 0
        positive = rate**2 if rate > 0 else 0
        stop_low.append(negative / (2 * down))
        stop_high.append(positive / (2 * up))
        low.append(-math.sqrt(max(0, 2 * down * (1 + coord) - negative)))
        high.append(math.sqrt(max(0, 2 * up * (1 - coord) - positive)))
    target = np.array([high[0], low[1], high[2]])
    goal = np.array([0.625, -0.75, 0.5])
    free = ~fixed
    block = mass[np.ix_(free, free)]
    load = np.array([-0.25, 0.5, 0.125])[free]
    stiffness = np.array([4, 3, 2])[free]
    damping = np.array([2, 1, 3])[free]
    bias = stiffness * (goal - position)[free] + damping * target[free]
    gain = damping + dt * stiffness
    predicted = np.linalg.solve(block / dt + np.diag(gain), block @ speed[free] / dt + bias + load)
    force = np.zeros(3)
    force[free] = np.clip(bias - gain * predicted, np.array([-0.5, -6, -2])[free], 2)
    actual = speed.copy()
    actual[free] += dt * np.linalg.solve(block, force[free] + load)
    return stop_low, stop_high, low, high, goal, target, [True]*3, [False]*3, force, actual


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_coupled_feedback(dtype, nenv):
    index = np.arange(nenv)
    mass = np.array([[2, 0.5, -0.25], [0.5, 3, 0.5], [-0.25, 0.5, 2]], dtype)
    inertia = mass * (1 + (index % 5).astype(dtype)[:, None, None] / 8)
    dt = (1 + (index % 3).astype(dtype)) / 32
    fixed = np.zeros((nenv, 3), bool)
    fixed[1::3, 2] = True
    position = np.tile(np.array([0.875, -0.75, 0.25], dtype), (nenv, 1))
    speed = np.tile(np.array([1, -0.5, 0.25], dtype), (nenv, 1))
    speed[::2, 1] *= -1
    speed[:, 0] -= index.astype(dtype) / 64
    for _ in range(3):
        rows = [_reference(position[row].astype(float), speed[row].astype(float), inertia[row].astype(float),
                           float(dt[row]), fixed[row]) for row in index]
        result = envelope.step(inertia, position, speed, [0.625, -0.75, 0.5], [5, -5, 5], [4, 3, 2], [2, 1, 3],
                               [-0.25, 0.5, 0.125], dt, -1, 1, [1, 2, 3], [2, 1, 1],
                               force_min=[-0.5, -6, -2], force_max=2, no_response=fixed)
        _reference_check(result, np.stack(rows, axis=1), dtype)
        np.testing.assert_array_equal(result.qvel[fixed], speed[fixed])
        np.testing.assert_array_equal(result.actuator_force[fixed], 0)
        assert result.actuator_force[0, 0] == -0.5
        assert result.qvel[0, 0] > result.velocity_max[0, 0]
        speed = result.qvel
        position = position + dt[:, None] * speed


def _case(case):
    if case == "passive":
        return dict(inertia=np.array([[[2, 1], [1, 2]]], np.float32), qpos=[.75, -.75], qvel=[1, -1],
                    target_qpos=[.25, -2], target_qvel=[2, -2], kp=4, kd=2, qfrc_applied=[0, 1],
                    timestep=.25, lower=-1, upper=1, brake_lower=2, brake_upper=2,
                    enabled=[True, False], force_min=[-1, 1])
    if case in ("lower", "upper"):
        side = -1 if case == "lower" else 1
        return dict(inertia=np.array([[[2]]], np.float32), qpos=side * .75, qvel=side * .5,
                    target_qpos=side * .5, target_qvel=side * 3, kp=8, kd=3, qfrc_applied=.25,
                    timestep=.125, lower=-1, upper=1, brake_lower=1, brake_upper=2)
    if case in ("return", "conflict", "zero"):
        values = dict(inertia=np.ones((7, 1, 1), np.float32), qpos=0, qvel=0, target_qpos=0,
                      target_qvel=np.array([-1, 1, 2, -2, .25, -.5, 3])[:, None], kp=4, kd=2,
                      qfrc_applied=.125, timestep=.25, lower=-1, upper=1, brake_lower=2, brake_upper=.5)
        if case == "return":
            values.update(qpos=np.array([1.25, -1.25, 1.125, -1.125, -.75, .875, .75])[:, None],
                          qvel=np.array([.5, -.25, -.5, .25, -.5, .5, -.75])[:, None])
        elif case == "conflict":
            values.update(velocity_min=np.array([2, -4, -.5, -3, .125, -1, -2.5])[:, None],
                          velocity_max=np.array([3, -3, .25, .5, 2, -.25, -2.25])[:, None])
        else:
            values.update(brake_lower=0, brake_upper=0, qvel=np.arange(-3, 4)[:, None] / 4,
                          no_response=True, force_min=1, inertia=np.zeros((7, 1, 1), np.float32))
        return values
    count = 129 if case == "tail" else 7
    env = np.arange(count)[:, None]
    mass = np.array([[2, .5, -.25], [.5, 3, .5], [-.25, .5, 2]], np.float32)
    fixed = np.zeros((count, 3), bool)
    enabled = np.ones_like(fixed)
    if case == "tail":
        fixed[:, 1] = env[:, 0] % 3 == 2
        enabled[:, 2] = env[:, 0] % 4 != 0
        fixed[-1] = [True, False, False]
    return dict(inertia=mass * (1 + (env % 5).astype(np.float32)[:, :, None] / 8),
                qpos=[.625, -.75, .5], qvel=[.5, -.25, -.5] + env / 1024,
                target_qpos=[2, -1.5, .125], target_qvel=[3, -3, .375], kp=[4, 3, 2], kd=[2, 1, 3],
                qfrc_applied=[-.25, .5, .125], timestep=.0625 + env[:, 0] / 2048,
                lower=-1 - env / 512, upper=1 + env / 256, brake_lower=[1, 2, 3] + env / 512,
                brake_upper=[2, 1, 1] + env / 256, velocity_min=[-3, -2, -.75], velocity_max=[2, 3, .75],
                force_min=[-.5, -6, -2], force_max=[.375, 2, 2], enabled=enabled, no_response=fixed)


def _compiled(kernel, data, folder):
    from tests.support import compiled

    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        directory = folder / str(index)
        directory.mkdir()
        path, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                              simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        for name, output in zip(kernel.writes, outputs, strict=True):
            assert output.shape == (128, kernel.G, data.qvel.shape[1], 1)
            if name in ("limited", "infeasible"):
                assert output.dtype == np.int32 and ((output == 0) | (output == 1)).all()
            else:
                assert output.dtype == np.float32
        chunks.append(outputs)
    return {name: np.concatenate(parts).reshape(-1, data.qvel.shape[1])[:data.nenv].astype(getattr(data, name).dtype)
            for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True)}


def _check(actual, expected, data):
    peak = 0.
    for name, reference in expected._asdict().items():
        value = actual[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype
        if reference.dtype == np.bool_:
            np.testing.assert_array_equal(value, reference)
            continue
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        error = np.abs(value[finite].astype(float) - reference[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference[finite].astype(float))))
        assert (ratio <= 1).all(), (name, ratio.max())
        peak = max(peak, ratio.max(initial=0))
    limits = {"target_qpos": (data.lower, data.upper), "actuator_force": (data.force_min, data.force_max),
              "velocity_min": (data.velocity_min,), "velocity_max": (data.velocity_max,)}
    for name, endpoints in limits.items():
        for endpoint in endpoints:
            at_limit = getattr(expected, name) == endpoint
            np.testing.assert_array_equal(actual[name][at_limit], endpoint[at_limit])
    fixed = data.no_response
    np.testing.assert_array_equal(actual["qvel"][fixed].view(np.uint32), data.qvel[fixed].view(np.uint32))
    np.testing.assert_array_equal(actual["actuator_force"][fixed | ~data.enabled], 0.)
    return peak


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case", ["lower", "upper", "return", "conflict", "zero", "passive", "coupled", "tail"])
def test_step(case, level, tmp_path, monkeypatch):
    from neuron_sim.actuation.pd.pd_stopping_envelope import kernel as device

    inputs = _case(case)
    expected = numpy_ref.step(**inputs)
    data = device.bind(**inputs)
    kernel = device.build(nv=data.qvel.shape[1])
    monkeypatch.delattr(numpy_ref, "step")
    if level == "nki":
        result = kernel.simulate(data)
        actual = {name: getattr(result, name) for name in kernel.writes}
    else:
        actual = _compiled(kernel, data, tmp_path)
    _check(actual, expected, data)
    if case == "passive":
        np.testing.assert_array_equal(actual["target_qvel"], [[0, 0]])
        assert actual["qvel"][0, 1] != data.qvel[0, 1]
