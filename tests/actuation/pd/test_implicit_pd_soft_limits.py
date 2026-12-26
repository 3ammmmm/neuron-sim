"""Closed-form scalar and independent end-state block equations, then resident soft-stop rounds compared with the
reference, before and after trn2 lowering."""

from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.pd.implicit_pd_soft_limits import reference as soft
from neuron_sim.primitives.chol.static import MIN_DIAGONAL
from neuron_sim.actuation.pd.implicit_pd_soft_limits import reference as numpy_ref
from tests.support.chip_probe import resources


def _reference_check(result, expected, dtype):
    assert result.active.dtype == np.int8
    np.testing.assert_array_equal(result.active, expected[3])
    ratios = []
    for actual, reference in zip(result[:3], expected[:3], strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        error = np.abs(actual.astype(float) - reference)
        ratios.append(np.max(error / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))))
    assert max(ratios) <= 1
    assert np.all(result.limit_force[result.active == 0] == 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('position,speed,target,side,cap', [
    (0, 0, 0, 0, 10),
    (0.25, -0.5, 0, 0, 10),
    (0.4375, 1, 1, 1, 10),
    (-0.4375, -1, -1, -1, 10),
    (0.625, 0, 0.75, 1, 10),
    (-0.625, 0, -0.75, -1, 10),
    (0.75, -0.25, 0.5, 1, 10),
    (0.625, -0.875, 0.25, 0, 10),
    (0.625, -2, 0, 0, 10),
    (-0.625, 2, 0, 0, 10),
    (0.4375, 0, 3, 1, 20),
    (0.4375, 0, 3, 0, 1),
    (0.625, 1, 3, 1, 1),
    (-0.625, -1, -3, -1, 1),
    (0.75, -12, -2, -1, 10),
])
def test_scalar(dtype, position, speed, target, side, cap):
    result = soft.solve(np.array([[[2]]], dtype), position, speed, target, 0, 8, 2, 0, 0.125,
                        -0.5, 0.5, 32, 1, -cap, cap)
    spring = 32 * (side * 0.5 - position) if side else 0
    drag = 5 if side else 0
    joint = (16 * speed + 8 * (target - position) + spring) / (19 + drag)
    drive = np.clip(8 * (target - position) - 3 * joint, -cap, cap)
    velocity = (16 * speed + drive + spring) / (16 + drag)
    reaction = spring - drag * velocity
    _reference_check(result, np.array([drive, reaction, velocity, side])[:, None, None], dtype)


def _dense(mass, position, speed, target, rate, load, dt, cap, rounds):
    size = len(speed)
    eye = np.eye(size)
    zero = np.zeros_like(eye)
    side = np.zeros(size)
    near = np.zeros(size, bool)
    tol = 16 * np.finfo(np.float32).eps
    for step in range(rounds + 1):
        active = np.diag(abs(side))
        matrix = np.block([
            [eye, -dt * eye, zero, zero],
            [zero, mass, -dt * eye, -dt * eye],
            [2 * eye, eye, eye, zero],
            [200 * active, 2 * active, zero, eye],
        ])
        rhs = np.concatenate([position, mass @ speed + dt * load, 2 * target + rate, 100 * side])
        drive = np.clip(np.split(np.linalg.solve(matrix, rhs), 4)[2], -cap, cap)
        matrix[2 * size:3 * size, :2 * size] = 0
        rhs[2 * size:3 * size] = drive
        reaction = np.split(np.linalg.solve(matrix, rhs), 4)[3]
        near |= (side != 0) & (abs(reaction) < tol)
        reaction = -side * np.maximum(-side * reaction, 0)
        velocity = speed + dt * np.linalg.solve(mass, drive + load + reaction)
        end = position + dt * velocity
        if step < rounds:
            near |= abs(abs(end) - 0.5) < tol * 1.5
            side = np.where(end < -0.5, -1, np.where(end > 0.5, 1, 0))
            pressure = side * (200 * (end - side * 0.5) + 2 * velocity)
            near |= (side != 0) & (abs(pressure) < tol)
            side = np.where(pressure > 0, side, 0)
    return drive, reaction, velocity, -np.sign(reaction), near


def _reference_batch(mass, position, speed, target, rate, load, dt, cap, rounds=3):
    inputs = mass, position, speed, target, rate, load, dt, cap
    before = [field.copy() for field in inputs]
    result = soft.solve(mass, position, speed, target, rate, 2, 1, load, dt, -0.5, 0.5, 200, 2,
                        -cap, cap, iterations=rounds)
    for field, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(field, original)
    rows = zip(*(field.astype(float) for field in before), strict=True)
    expected = np.stack([_dense(*row, rounds) for row in rows], axis=1)
    assert expected[4].mean() <= 0.01
    _reference_check(result, expected, mass.dtype.type)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rounds', [1, 2, 4])
def test_coupled_switch(dtype, rounds):
    mass = np.array([[[2, 1], [1, 2]]], dtype)
    position = np.array([[0.48, 0.45]], dtype)
    speed = np.array([[1, 0.45]], dtype)
    result = _reference_batch(mass, position, speed, position, speed, np.zeros_like(speed), np.array([0.1], dtype),
                              np.full_like(speed, 5), rounds)
    np.testing.assert_array_equal(result.active, [[1, int(rounds > 1)]])
    assert result.actuator_force[0, 1] < 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_three_frames(dtype, nenv):
    rng = np.random.default_rng(52)
    mass = np.broadcast_to([[2, 0.625], [0.625, 1.5]], (nenv, 2, 2)).astype(dtype)
    position = rng.uniform(-0.55, 0.55, (nenv, 2)).astype(dtype)
    speed = rng.uniform(-1, 1, position.shape).astype(dtype)
    dt = rng.uniform(0.05, 0.125, nenv).astype(dtype)
    cap = rng.uniform(0.25, 2, position.shape).astype(dtype)
    position[0], speed[0] = [0.49, -0.49], [1, -1]
    for frame in range(3):
        target, rate, load = rng.uniform(-1, 1, (3, nenv, 2)).astype(dtype)
        result = _reference_batch(mass, position, speed, target, rate, load, dt, cap)
        if frame == 0:
            np.testing.assert_array_equal(result.active[0], [1, -1])
        speed = result.qvel
        position = position + dt[:, None] * speed


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_masks_and_prescribed_velocity(dtype):
    mass = np.array([[[2, 1, 0], [1, 2, 0], [0, 0, 0]]], dtype)
    result = soft.solve(mass, 1, [0, 0, -0.25], 2, 0, 8, 2, [0, 0, 10], 0.125,
                        -np.inf, 0.5, 32, 1, 1, 2, enabled=[False, True, True],
                        limited=[True, False, True], no_response=[False, False, True])
    np.testing.assert_array_equal(result.actuator_force, [[0, 2, 0]])
    np.testing.assert_array_equal(result.active, [[1, 0, 0]])
    assert result.qvel[0, 2] == -0.25
    velocity = np.linalg.solve([[21, 8], [8, 16]], [-16, 2])
    _reference_check(result, np.array([[0, 2, 0], [-16 - 5 * velocity[0], 0, 0], [*velocity, -0.25], [1, 0, 0]])[:, None],
                     dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_response_gains(dtype):
    result = soft.solve(np.eye(2, dtype=dtype)[None], [-1, 1], 0, 0, 0, 0, 0, [1, -1], 0.125,
                        -0.5, 0.5, 0, 0)
    np.testing.assert_array_equal(result[:2], np.zeros((2, 1, 2)))
    np.testing.assert_array_equal(result.active, [[0, 0]])
    np.testing.assert_array_equal(result.qvel, [[0.125, -0.125]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_in_three_frames(dtype):
    position = np.array([[0.625]], dtype)
    speed = np.array([[-0.25]], dtype)
    for side in (1, 1, 0):
        result = soft.solve(np.array([[[2]]], dtype), position, speed, 0, 0, 0, 0, 0, 0.125,
                            -0.5, 0.5, 32, 1)
        bias = 32 * (0.5 - position.astype(float)) * side
        velocity = (16 * speed.astype(float) + bias) / (16 + 5 * side)
        _reference_check(result, (np.zeros_like(speed), bias - 5 * side * velocity, velocity, [[side]]), dtype)
        speed = result.qvel
        position = position + 0.125 * speed


TOL = 16 * np.finfo(np.float32).eps
CASES = [("release", step) for step in (1, 2, 3)] + [("switch", step) for step in (1, 2, 4)] + [
    ("upper", 3), ("lower", 2), ("return", 3), ("cross", 1), ("masks", 2), ("free", 1),
    ("mixed", 3), ("tail", 3),
]


def _kernel_batch(nenv):
    rng = np.random.default_rng(152)
    shape = (nenv, 2)
    mass = np.broadcast_to([[2, 0.625], [0.625, 1.5]], (nenv, 2, 2)).astype(np.float32)
    mass[:, 0, 0] += rng.uniform(0, 1, nenv)
    pos = rng.uniform(-0.65, 0.65, shape)
    vel, goal, rate, load = rng.uniform(-1, 1, (4, *shape))
    cap = rng.uniform(0.25, 2, shape)
    enabled, limited, fixed = rng.random((3, *shape)) > np.array([0.15, 0.15, 0.9])[:, None, None]
    pos[-1], vel[-1] = [0.49, -0.49], [1, -1]
    fixed[-1], enabled[-1], limited[-1] = False, True, True
    return (mass, pos, vel, goal, rate, 2, 1, load, rng.uniform(0.05, 0.125, nenv),
            -0.5, 0.5, 32, 2, -cap, cap, enabled, limited, fixed)


def _inputs(case):
    if case == "mixed" or case == "tail":
        return _kernel_batch(7 if case == "mixed" else 129)
    if case == "release":
        mass = np.array([[[2, 1.5], [1.5, 2]]], np.float32)
        return mass, [0.25, 0.25], [2, 1.5], [2, -0.5], 0, 8, 2, 0, 0.125, -0.5, 0.5, 64, 4, -3, 3
    if case == "switch":
        mass = np.array([[[2, 1], [1, 2]]], np.float32)
        return mass, [0.48, 0.45], [1, 0.45], [0.48, 0.45], [1, 0.45], 2, 1, 0, 0.1, -0.5, 0.5, 200, 2, -5, 5
    if case == "masks":
        mass = np.array([[[2, 1, 0.5], [1, 2, 1], [0.5, 1, 0]]], np.float32)
        return (mass, 1, [0, 0, -0.25], 2, 0, 8, 2, [0, 0, 10], 0.125, -np.inf, 0.5, 32, 1, 1, 2,
                [False, True, True], [True, False, True], [False, False, True])
    mass = np.array([[[2]]], np.float32)
    if case == "free":
        return mass, 0.1, -0.25, 0.25, 0.5, 8, 2, 1, 0.125, -np.inf, np.inf, 0, 0
    pos, vel, goal, cap = {"upper": (0.625, 1, 3, 1), "lower": (-0.625, -1, -3, 1),
                           "return": (0.625, -3, 0, 2), "cross": (0.75, -12, -2, 10)}[case]
    return mass, pos, vel, goal, 0, 8, 2, 0, 0.125, -0.5, 0.5, 32, 1, -cap, cap


def _reference(args, rounds, data):
    factor, solve = numpy_ref._chol.factor, numpy_ref._chol.solve
    velocities = []
    singular = np.zeros(data.nenv, bool)

    def record_factor(matrix):
        lower, failed = factor(matrix)
        singular[:] |= (np.diagonal(lower, axis1=1, axis2=2)**2 < 64 * MIN_DIAGONAL).any(axis=1)
        return lower, failed

    def record_solve(lower, rhs):
        delta = solve(lower, rhs)
        velocities.append(data.qvel + delta)
        return delta

    with patch.object(numpy_ref._chol, "factor", record_factor), patch.object(numpy_ref._chol, "solve", record_solve):
        expected = numpy_ref.solve(*args, iterations=rounds)
    near = np.zeros_like(data.limited)
    gain = data.limit_kd + data.timestep * data.limit_kp
    for velocity, refit in zip(velocities[1::3][:-1], velocities[3::3], strict=True):
        end = data.qpos + data.timestep * velocity
        for side, bound in ((-1, data.lower), (1, data.upper)):
            valid = data.limited & ~data.no_response & np.isfinite(bound)
            for pos in (data.qpos, end):
                near |= valid & (abs(pos - bound) < TOL * (1 + abs(bound)))
            crossed = valid & ((side * (data.qpos - bound) > 0) | (side * (end - bound) > 0))
            spring = data.limit_kp * np.where(crossed, bound - data.qpos, 0)
            near |= crossed & (abs(spring - gain * velocity) < TOL * (1 + abs(gain * velocity)))
            chosen = crossed & (side * (spring - gain * velocity) < 0)
            near |= chosen & (abs(spring - gain * refit) < TOL)
    assert near.mean() <= 0.01 and not singular.any()
    return expected


def _kernel_check(case, rounds, actual, expected, data):
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == "active":
            np.testing.assert_array_equal(got, want)
            continue
        error = abs(got.astype(float) - want)
        ratio = error / (TOL * (1 + abs(want.astype(float))))
        assert ratio.max() <= 1
        fixed = data.no_response
        np.testing.assert_array_equal(got[fixed].view(np.uint32), want[fixed].view(np.uint32))
    clipped = (expected.actuator_force == data.force_min) | (expected.actuator_force == data.force_max)
    np.testing.assert_array_equal(actual.actuator_force[clipped], expected.actuator_force[clipped])
    assert not actual.actuator_force[~data.enabled].any()
    assert not actual.limit_force[expected.active == 0].any()
    if case == "release":
        np.testing.assert_array_equal(actual.active, [[rounds % 2, 0]])
    if case == "switch":
        np.testing.assert_array_equal(actual.active, [[1, int(rounds > 1)]])


@pytest.mark.simulator
@pytest.mark.parametrize("case,rounds", CASES)
def test_level1(case, rounds):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.implicit_pd_soft_limits import kernel

    args = _inputs(case)
    data = kernel.bind(*args)
    expected = _reference(args, rounds, data)
    with _testing.simulator_only():
        actual = kernel.solve(*args, iterations=rounds)
    _kernel_check(case, rounds, actual, expected, data)


@pytest.mark.compiled
@pytest.mark.parametrize("case,rounds", CASES)
def test_level2(case, rounds, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.implicit_pd_soft_limits import kernel
    from tests.support import compiled

    args = _inputs(case)
    data = kernel.bind(*args)
    expected = _reference(args, rounds, data)
    size = data.qvel.shape[1]
    program = kernel.build(nv=size, iterations=rounds)
    batches = []
    for index, inputs in enumerate(program.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags("--internal-print-after=coloring_allocator_sb"):
            _, results = compiled.compile_trn2(program.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
        report = resources(folder)
        assert report["neff_bytes"] > 0
        assert 0 < report["sbuf_bytes_per_partition"] <= _conv.CAPACITY
        assert report["instructions"]["DMA"] == program.instructions["DMA"]
        for tile, dtype in zip(results, (np.float32, np.float32, np.float32, np.int32), strict=True):
            assert tile.shape == (128, 1, size, 1) and tile.dtype == dtype
        assert np.isin(results[-1], [-1, 0, 1]).all()
        batches.append(results)
    fields = [np.concatenate(parts).reshape(-1, size)[:data.nenv] for parts in zip(*batches, strict=True)]
    fields[-1] = fields[-1].astype(np.int8)
    _kernel_check(case, rounds, kernel.SoftLimitResult(*fields), expected, data)
