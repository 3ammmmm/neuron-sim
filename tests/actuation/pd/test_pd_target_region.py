"""Closed-form spheres, scalar Newton projections and implicit force balance.

Exercise the same runtime ellipsoids in both execution modes.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_target_region import reference as pd_target_region
from neuron_sim.actuation.pd.pd_target_region import reference as numpy_ref


def _compare(actual, expected, field="qpos"):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)
    else:
        segment = {"qpos": "integrate_euler", "qvel": "integrate_euler", "qacc_smooth": "solve_m"}
        testing.assert_fields({field: actual}, {field: expected}, segment.get(field, "actuation"))


def _sphere(dtype, speed, **changes):
    args = dict(xpos=[4, 6, 3], center=[1, 2, 3], rotation=np.eye(3), semiaxes=[3, 3, 3],
                jacp=np.eye(3), qvel=[0.6 * speed - 0.8, 0.8 * speed + 0.6, 2],
                mass_response=np.eye(3, dtype=dtype)[None], kp=4, kd=2, timestep=0.25)
    return pd_target_region.step(**(args | changes))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("speed,force", [(5, -23 / 1.75), (1, -9 / 1.25), (-3, -5 / 1.25), (-10, 0)])
def test_sphere(dtype, speed, force):
    result = _sphere(dtype, speed)
    _compare(result.closest, [[2.8, 4.4, 3]])
    _compare(result.normal, [[0.6, 0.8, 0]])
    _compare(result.distance, [2])
    _compare(result.feedback, [force], "actuator_force")
    _compare(result.qfrc_actuator, [[0.6 * force, 0.8 * force, 0]], "qfrc_actuator")
    np.testing.assert_array_equal(result.qvel[:, 2], 2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("speed,force", [(3, -4), (-2, 0)])
def test_outward_damping_only(dtype, speed, force):
    result = _sphere(dtype, speed, kp=0)
    _compare(result.feedback, [force], "actuator_force")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_closed_region(dtype):
    points = np.tile([1, 2, 3], (129, 1)).astype(dtype)
    points[1:128, 1] += 2
    points[-1, 0] += 3
    result = _sphere(dtype, 8, xpos=points, mass_response=np.tile(np.eye(3, dtype=dtype), (129, 1, 1)),
                     force_min=1, force_max=2)
    np.testing.assert_array_equal(result.closest, points, strict=True)
    for value in result[1:8]:
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.qvel, np.tile(np.array([4, 7, 2], dtype), (129, 1)), strict=True)
    if dtype == np.float32:
        level = np.sum(((points.astype(float) - [1, 2, 3]) / 3) ** 2, axis=1)
        count = np.count_nonzero(np.abs(level - 1) < 32 * np.finfo(dtype).eps)
        assert count <= len(points) / 100


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_no_response(dtype):
    result = _sphere(dtype, 5, mass_response=np.diag(np.array([0, 0, 1], dtype))[None])
    assert result.outside[0]
    for value in result[4:8]:
        np.testing.assert_array_equal(value, 0)


def _reference(xpos, center, rotation, semiaxes, jacp, qvel, mass_response, kp, kd, timestep, force_min, force_max):
    local = rotation.T @ (xpos - center)
    outside = np.linalg.norm(local / semiaxes) > 1
    closest, normal, distance = xpos, np.zeros(3), 0.0
    if outside:
        multiplier = 0.0
        for _ in range(80):
            denom = semiaxes**2 + multiplier
            point = local * semiaxes**2 / denom
            terms = (point / semiaxes)**2
            update = (sum(terms) - 1) / (2 * sum(terms / denom))
            if multiplier + update == multiplier:
                break
            multiplier += update
        closest = center + rotation @ point
        distance = np.linalg.norm(xpos - closest)
        normal = (xpos - closest) / distance

    def residual(force):
        trial = qvel + timestep * mass_response @ (jacp @ (force * normal))
        speed = normal @ (jacp.T @ trial)
        return force + kp * max(distance + timestep * speed, 0) + kd * max(speed, 0)

    low, high = -residual(0), 0.0
    for _ in range(64):
        force = (low + high) / 2
        if residual(force) > 0:
            high = force
        else:
            low = force
    raw = jacp @ (normal * force)
    submitted = np.clip(raw, force_min, force_max)
    qacc = mass_response @ submitted
    end = qvel + timestep * qacc
    velocity = jacp.T @ end
    return closest, normal, distance, outside, force, raw, submitted, qacc, end, velocity, xpos + timestep * velocity


def _batch(dtype, nenv):
    rng = np.random.default_rng(51)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape))

    rotation, _ = np.linalg.qr(sample(3, 3))
    center = sample(3)
    axes = [0.7, 1.35, 2.2] + sample(3) * 0.4
    local = axes * ([1.2, -0.9, 0.8] + sample(3) * 0.5)
    local[2::3] *= 0.25
    basis = sample(5, 5)
    values = dict(xpos=center + (rotation @ local[..., None])[..., 0], center=center, rotation=rotation,
                  semiaxes=axes, jacp=sample(5, 3), qvel=sample(5),
                  mass_response=basis @ basis.swapaxes(1, 2) + np.eye(5),
                  kp=1 + sample(), kd=0.7 + sample(), timestep=0.2 + 0.2 * sample(),
                  force_min=-0.15 + 0.2 * sample(5), force_max=0.15 + 0.2 * sample(5))
    return {name: value.astype(dtype) for name, value in values.items()}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_scalar_root_and_limited_response(dtype, nenv):
    inputs = _batch(dtype, nenv)
    before = {key: value.copy() for key, value in inputs.items()}
    rows = [_reference(**{key: value[index].astype(float) for key, value in inputs.items()}) for index in range(nenv)]
    result = pd_target_region.step(**inputs)
    fields = ("qpos", "qpos", "qpos", None, "actuator_force", "qfrc_actuator", "qfrc_actuator",
              "qacc_smooth", "qvel", "qvel", "qpos")
    for actual, expected, field in zip(result, zip(*rows, strict=True), fields, strict=True):
        if field is None:
            np.testing.assert_array_equal(actual, np.array(expected), strict=True)
        else:
            assert actual.dtype == dtype
            _compare(actual, expected, field)
    for key, value in inputs.items():
        np.testing.assert_array_equal(value, before[key], strict=True)
    if nenv == 129:
        assert np.any(result.unlimited_force > inputs["force_max"])
        assert np.any(result.unlimited_force < inputs["force_min"])
        np.testing.assert_array_equal(result.qvel[~result.outside], inputs["qvel"][~result.outside])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nonradial_projection(dtype):
    result = _sphere(dtype, 0, center=0, semiaxes=[1, 2, 3], xpos=[1.8, 2.4, 0])
    _compare(result.closest, [[0.6, 1.6, 0]])
    _compare(result.normal, [[3 / np.sqrt(13), 2 / np.sqrt(13), 0]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rotation_equivariance(dtype):
    inputs = _batch(dtype, 129)
    turn = np.array([[0, -0.8, 0.6], [0, 0.6, 0.8], [-1, 0, 0]], dtype=dtype)
    original = pd_target_region.step(**inputs)
    for name in ("center", "xpos", "jacp"):
        inputs[name] = inputs[name] @ turn.T
    inputs["rotation"] = turn @ inputs["rotation"]
    rotated = pd_target_region.step(**inputs)
    for name, actual, reference in zip(original._fields, rotated, original, strict=True):
        if name == "outside":
            np.testing.assert_array_equal(actual, reference)
        else:
            if name in ("closest", "normal", "velocity", "xpos"):
                reference = reference @ turn.T
            _compare(actual, reference)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis", [0, -1, np.inf])
def test_invalid_axes(dtype, axis):
    with pytest.raises(ValueError, match="semiaxes"):
        _sphere(dtype, 0, semiaxes=[1, axis, 2])


SPHERE_SPEEDS = {"outward": 5, "reversal": 1, "inward": -3, "release": -10}
CASES = ("nonradial", "crossing", "tangent", "locked", "damping", "closed", "rotated", "unpowered", *SPHERE_SPEEDS)
EPS = 16 * np.finfo(np.float32).eps


def _inputs(case):
    if case == "rotated":
        return _batch(np.float32, 129)
    nenv = 129 if case == "closed" else (1 if case == "nonradial" else 7)
    inputs = dict(xpos=[1.8, 2.4, 0], center=0, rotation=np.eye(3), semiaxes=[1, 2, 3], jacp=np.eye(3),
                  qvel=[0.5, -0.25, 2], mass_response=np.tile(np.eye(3, dtype=np.float32), (nenv, 1, 1)),
                  kp=2, kd=1, timestep=0.25)
    if case in SPHERE_SPEEDS:
        speed = SPHERE_SPEEDS[case]
        inputs.update(xpos=[4, 6, 3], center=[1, 2, 3], semiaxes=3, kp=4, kd=2,
                      qvel=[0.6 * speed - 0.8, 0.8 * speed + 0.6, 2])
    elif case == "unpowered":
        inputs.update(kp=0, kd=0, force_min=1, force_max=2)
    elif case == "crossing":
        speeds = np.array([2, -2, 1, -1, -5, 0, 0.5])
        inputs.update(xpos=[1, 0, 0], semiaxes=np.column_stack((np.linspace(1.15, 0.75, nenv), np.ones((nenv, 2)))),
                      qvel=speeds[:, None] * [1, 0, 0])
    elif case == "tangent":
        inputs.update(xpos=[2, 0, 0], qvel=[0, 3, -2], force_min=[-0.3, 1, -4], force_max=[1, 4, -1])
    elif case == "locked":
        inputs.update(mass_response=np.tile(np.diag([0, 0, 1]).astype(np.float32), (nenv, 1, 1)), force_min=1)
    elif case == "damping":
        inputs.update(kp=0, xpos=[-2, 0, 0], jacp=[[1, 0, 0]], qvel=np.arange(-3, 4)[:, None],
                      mass_response=np.ones((nenv, 1, 1), np.float32), force_max=0.75)
    elif case == "closed":
        points = np.zeros((nenv, 3), np.float32)
        points[1:-1, 1] = 1.5
        points[-1, 0] = 1
        inputs.update(xpos=points, force_min=1, force_max=2)
    return inputs


def _check(data, result, expected):
    from neuron_sim.actuation.pd.pd_target_region import kernel as region

    local = (data.rotation.swapaxes(1, 2) @ (data.xpos - data.center)[..., None])[..., 0]
    level = np.sum((local / data.semiaxes)**2, axis=1)
    threshold = np.count_nonzero(np.abs(level - 1) < 2 * EPS)
    assert threshold <= 0.01 * data.nenv
    np.testing.assert_array_equal(result.outside, expected.outside, strict=True)
    for name in region.BINDING.writes:
        if name == "outside":
            continue
        actual, reference = getattr(result, name), getattr(expected, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        error = np.abs(actual.astype(float) - reference)
        ratio = error / (EPS * (1 + np.abs(reference.astype(float))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, actual[worst], reference[worst])
    inside = ~expected.outside
    np.testing.assert_array_equal(result.closest[inside], data.xpos[inside])
    np.testing.assert_array_equal(result.normal[inside], 0)
    np.testing.assert_array_equal(result.distance[inside], 0)
    inactive = expected.feedback == 0
    for name in ("feedback", "unlimited_force", "qfrc_actuator", "qacc"):
        np.testing.assert_array_equal(getattr(result, name)[inactive], 0)
    np.testing.assert_array_equal(result.qvel[inactive], data.qvel[inactive])
    force = expected.qfrc_actuator
    fixed = (force == data.force_min) | (force == data.force_max) | (force == 0)
    np.testing.assert_array_equal(result.qfrc_actuator[fixed], force[fixed])


def _compiled(kernel, data, folder):
    from neuron_sim.actuation.pd.pd_target_region import kernel as region
    from tests.support import compiled

    parts = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        path, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        batch = []
        for name, tile in zip(kernel.writes, outputs, strict=True):
            assert tile.dtype == np.float32 and tile.shape[:2] == (128, kernel.G)
            if name == "outside":
                assert np.all((tile == 0) | (tile == 1))
                tile = tile.astype(bool)
            batch.append(tile.reshape(128 * kernel.G, *getattr(data, name).shape[1:]))
        parts.append(batch)
    return region.RegionResult(*(np.concatenate(chunks)[:data.nenv] for chunks in zip(*parts, strict=True)))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mode", [pytest.param("nki", marks=pytest.mark.simulator),
                                  pytest.param("trn2", marks=pytest.mark.compiled)])
def test_region(case, mode, tmp_path):
    import nki

    from neuron_sim.actuation.pd.pd_target_region import kernel as region

    inputs = _inputs(case)
    data = region.bind(**inputs)
    expected = numpy_ref.step(**inputs)
    with patch.object(numpy_ref, "step", side_effect=AssertionError("reference fallback")):
        if mode == "nki":
            with patch.object(nki, "simulate", wraps=nki.simulate) as simulate:
                result = region.step(**inputs)
                assert simulate.call_count == (data.nenv + 127) // 128
        else:
            result = _compiled(region.build(nv=data.qvel.shape[1]), data, tmp_path)
    _check(data, result, expected)
    if case in SPHERE_SPEEDS:
        force = {"outward": -23 / 1.75, "reversal": -9 / 1.25, "inward": -5 / 1.25, "release": 0}[case]
        assert np.all(np.abs(result.feedback.astype(float) - force) <= EPS * (abs(force) + 1))
        np.testing.assert_array_equal(result.qvel[:, 2], 2)
    elif case == "tangent":
        np.testing.assert_array_equal(result.qvel[:, 1:], data.qvel[:, 1:])
    elif case == "crossing":
        after = np.sum((result.xpos / data.semiaxes)**2, axis=1) > 1
        assert np.any(after & ~result.outside) and np.any(~after & result.outside)
    elif case == "rotated":
        assert np.any(result.unlimited_force < data.force_min) and np.any(result.unlimited_force > data.force_max)
