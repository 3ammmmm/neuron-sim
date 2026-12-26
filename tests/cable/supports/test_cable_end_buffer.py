"""Closed-form and independent scalar checks for guided cable endpoints.

The kernel cases compare every committed field with the reference using independent float32 spring loads.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_end_buffer.reference import run
from neuron_sim.cable.core.cable_axial_force import reference as cable_axial_force
from neuron_sim.cable.supports.cable_end_buffer import reference as cable_end_buffer


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.mark.parametrize('pull', [0, 4])
def test_mass_spring_solution(dtype, pull):
    """For k dt²/m = 1 the shifted recurrence has roots exp(±i π/3)."""
    force = np.array([[0, -pull, 0]], dtype=dtype)
    equilibrium = pull / 8
    offset = dtype(equilibrium + 1)
    speed = dtype(0)
    for step in range(1, 13):
        result = run([1, 3, 2], [0, -5, 0], offset, speed, force, 2, 8, 0, -3, 3, 0.5)
        phase = (step % 6) * math.pi / 3
        expected = equilibrium + round(math.cos(phase) - math.sin(phase) / math.sqrt(3))
        rate = -2 * round(2 * math.sin(phase) / math.sqrt(3))
        np.testing.assert_array_equal(result.displacement, [expected])
        np.testing.assert_array_equal(result.speed, [rate])
        np.testing.assert_array_equal(result.position, [[1, 3 - expected, 2]])
        np.testing.assert_array_equal(result.velocity, [[0, -rate, 0]])
        np.testing.assert_array_equal(result.limit, 0)
        np.testing.assert_array_equal(result.released, False)
        offset, speed = result.displacement, result.speed


@pytest.mark.parametrize('pull', [0, -6, 6])
def test_transverse_load(dtype, pull):
    force = np.array([[[pull, 12, -16]]], dtype=dtype)
    result = run([1, 2, 3], [2, 0, 0], 0, 0, force, 2, 8, 1, -2, 2, 0.25)
    np.testing.assert_array_equal(result.axial_force, [[pull]])
    np.testing.assert_array_equal(result.speed, [[pull / 8]])
    np.testing.assert_array_equal(result.position, [[[1 + pull / 32, 2, 3]]])
    np.testing.assert_array_equal(result.support_reaction, [[[0, -12, 16]]])
    np.testing.assert_array_equal(result.endpoint_force, [[[pull, 0, 0]]])
    np.testing.assert_array_equal(result.stop_force, 0)


@pytest.mark.parametrize('side', [-1, 1])
def test_hit_hold_release_and_rebound(dtype, side):
    offset, speed = 0, side * 2
    for pull, distance, rate, stop, reaction, limit, released in [
        (10, 1, 0, -12, -14, 1, False),
        (10, 1, 0, -6, -10, 1, False),
        (0, 0, -2, 0, -4, 0, True),
        (0, -0.5, -1, 0, 2, 0, False),
    ]:
        force = np.array([[0, 0, side * pull]], dtype=dtype)
        result = run([0, 0, 0], [0, 0, 1], offset, speed, force, 1, 4, 1, -1, 1, 0.5)
        np.testing.assert_array_equal(result.displacement, [side * distance])
        np.testing.assert_array_equal(result.speed, [side * rate])
        np.testing.assert_array_equal(result.stop_force, [side * stop])
        np.testing.assert_array_equal(result.support_reaction, [[0, 0, side * reaction]])
        np.testing.assert_array_equal(result.endpoint_force, [[0, 0, side * (pull + reaction)]])
        np.testing.assert_array_equal(result.limit, [side * limit])
        np.testing.assert_array_equal(result.released, [released])
        offset, speed = result.displacement, result.speed


def test_exact_arrival_and_inward_motion(dtype):
    offset = np.zeros(129, dtype=dtype)
    offset[1] = -1
    speed = np.ones_like(offset)
    speed[-1] = 2
    force = np.zeros((129, 3), dtype=dtype)
    force[1, 0] = -1
    result = run([0, 0, 0], [1, 0, 0], offset, speed, force, 1, 0, 0, -1, 1, 0.5)
    np.testing.assert_array_equal(result.limit, np.arange(129) == 128)
    np.testing.assert_array_equal(result.released, np.arange(129) == 1)
    np.testing.assert_array_equal(result.displacement[[1, -1]], [-0.75, 1])
    np.testing.assert_array_equal(result.speed[[1, -1]], [0.5, 0])
    np.testing.assert_array_equal(result.stop_force[[1, -1]], [0, -4])
    np.testing.assert_array_equal(offset[[1, -1]], [-1, 0])
    np.testing.assert_array_equal(speed[[1, -1]], [1, 2])


def scalar_step(origin, axis, offset, speed, force, mass, stiffness, damping, lower, upper, dt):
    unit = [component / math.hypot(*axis) for component in axis]
    terms = [component * load for component, load in zip(unit, force, strict=True)]
    pull = math.fsum(terms)
    spring, damper = -stiffness * offset, -damping * speed
    momentum = mass * speed + dt * (pull + spring + damper)
    trial = offset + dt * momentum / mass
    if trial <= lower:
        distance, rate, limit = lower, 0., -1
    elif trial >= upper:
        distance, rate, limit = upper, 0., 1
    else:
        distance, rate, limit = trial, momentum / mass, 0
    stop = -momentum / dt if limit else 0.
    released = (offset in (lower, upper)) and distance != offset
    direction = np.array(unit)
    guide = pull * direction - force
    reaction = guide + (spring + damper + stop) * direction
    expected = dict(displacement=distance, speed=rate, position=origin + distance * direction,
                    velocity=rate * direction, axial_force=pull, stop_force=stop, support_reaction=reaction,
                    endpoint_force=mass * (rate - speed) / dt * direction, limit=limit, released=released)
    scale = sum(map(abs, terms)) + abs(spring) + abs(damper)
    sums = dict(axial_force=sum(map(abs, terms)), stop_force=scale + abs(mass * speed / dt),
                support_reaction=abs(force) + (scale + abs(stop)) * abs(direction),
                endpoint_force=(scale + abs(stop)) * abs(direction))
    margin = min(abs(trial - bound) / (1 + abs(bound)) for bound in (lower, upper))
    return expected, sums, margin


def test_scalar_replay_129(dtype):
    rng = np.random.default_rng(3201)
    shape = (129, 2)

    def sample(low, high, size=shape):
        return rng.uniform(low, high, size).astype(dtype)

    origin = sample(-1, 1, (*shape, 3))
    axis = sample(-2, 2, (*shape, 3))
    offset, speed = sample(-0.3, 0.3), sample(-1, 1)
    params = (sample(0.5, 2), sample(2, 6), sample(0, 1), sample(-0.7, -0.4), sample(0.4, 0.8), sample(0.1, 0.25))
    peak = {}
    threshold_count = 0
    for amplitude in (8, 8, 0, 0, 5):
        force = sample(-amplitude, amplitude, origin.shape)
        inputs = (origin, axis, offset, speed, force, *params)
        rounded = [array.astype(np.float64) for array in inputs]
        reference = [scalar_step(*(array[index] for array in rounded)) for index in np.ndindex(shape)]
        result = run(*inputs)
        threshold_count += sum(margin < 16 * np.finfo(np.float32).eps for _, _, margin in reference)
        for field, actual in result._asdict().items():
            values = np.array([expected[field] for expected, _, _ in reference])
            expected = values.reshape(*shape, *values.shape[1:])
            if field in ('limit', 'released'):
                assert actual.dtype == (np.int8 if field == 'limit' else np.bool_)
                np.testing.assert_array_equal(actual, expected)
                continue
            assert actual.dtype == dtype and actual.shape == expected.shape
            scale = np.array([sums.get(field, abs(row[field])) for row, sums, _ in reference]).reshape(expected.shape)
            ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
            assert np.all(ratio <= 1), (field, ratio.max())
            peak[field] = max(peak.get(field, 0), ratio.max().item())
        stopped = result.limit != 0
        np.testing.assert_array_equal(result.speed[stopped], 0)
        np.testing.assert_array_equal(result.stop_force[~stopped], 0)
        offset, speed = result.displacement, result.speed
    assert threshold_count == 0


def _reference(data):
    direction = data.axis / np.hypot.reduce(data.axis, axis=-1, keepdims=True)
    start = data.origin + data.displacement[..., None] * direction
    spring = cable_axial_force.run(start, data.other_position, data.rest_length, data.cable_stiffness, True)
    pull = np.where(spring.extension[..., None] > 0, spring.force_start, np.float32(0))
    return cable_end_buffer.run(data.origin, data.axis, data.displacement, data.speed, pull, data.mass,
                                data.stiffness, data.damping, data.lower, data.upper, data.dt)


def _compiled(kernel, data, folder):
    from neuron_sim.cable.supports.cable_end_buffer import kernel as buffer

    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        chunk = []
        for name, value in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            width = 3 if host.ndim > data.speed.ndim else 1
            assert value.shape == (128, 1, data.speed[0].size, width)
            if name in ('limit', 'released'):
                assert value.dtype == np.int32
                assert np.isin(value, (-1, 0, 1) if name == 'limit' else (0, 1)).all()
            else:
                assert value.dtype == np.float32
            chunk.append(value.reshape(128, *host.shape[1:]).astype(host.dtype, copy=False))
        chunks.append(chunk)
    return buffer.CableEndBuffer(*(np.concatenate(parts)[:data.nenv] for parts in zip(*chunks, strict=True)))


def _check(actual, expected):
    worst = (0., '', ())
    max_error = 0.
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == ref.dtype and got.shape == ref.shape
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        assert np.isfinite(got).all()
        error = np.abs(got.astype(np.float64) - ref)
        max_error = max(max_error, float(error.max()))
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(ref.astype(np.float64))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, tuple(map(int, index))))
        assert ratio[index] <= 1, (name, index, got[index], ref[index], ratio[index])
    arrested = (expected.limit != 0) & (expected.speed == 0)
    np.testing.assert_array_equal(actual.speed[arrested], 0)
    np.testing.assert_array_equal(actual.velocity[arrested], 0)
    np.testing.assert_array_equal(actual.displacement[arrested], expected.displacement[arrested])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def step(request, tmp_path, monkeypatch):
    from neuron_sim.cable.supports.cable_end_buffer import kernel as buffer

    kernels = {}
    frame = 0

    def advance(**inputs):
        nonlocal frame
        data = buffer._pack(**inputs)
        expected = _reference(data)
        if request.param == 'nki':
            actual = buffer.run(**inputs)
        else:
            count = data.speed[0].size
            if count not in kernels:
                kernels[count] = buffer.build(count)
            actual = _compiled(kernels[count], data, tmp_path / str(frame))
        frame += 1
        _check(actual, expected)
        return actual

    return advance


@pytest.mark.parametrize('side', [-1, 1])
def test_hit_hold_release_rebound(step, side):
    distance, speed = 0, side * 2
    for other, offset, rate, stop, released in ((3, 1, 0, -12, False), (4, 1, 0, -6, False),
                                                (1, 0, -2, 0, True), (0, -.5, -1, 0, False)):
        result = step(origin=0, axis=[0, 0, 2], displacement=distance, speed=speed,
                      other_position=np.array([[0, 0, side * other]], np.float32), rest_length=1,
                      cable_stiffness=5, mass=1, stiffness=4, damping=1, lower=-1, upper=1, dt=.5)
        np.testing.assert_array_equal(result.released, released)
        np.testing.assert_array_equal(result.limit, side if offset == 1 else 0)
        np.testing.assert_allclose(result.stop_force, side * stop, rtol=16 * np.finfo(np.float32).eps, atol=0)
        distance, speed = result.displacement, result.speed
        for got, value in ((distance, side * offset), (speed, side * rate)):
            assert abs(got.item() - value) <= 16 * np.finfo(np.float32).eps * (1 + abs(value))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_oblique_pairs(step, nenv):
    rng = np.random.default_rng(132)
    shape = (nenv, 2)
    origin = rng.uniform(-1, 1, (*shape, 3)).astype(np.float32)
    other = origin + rng.uniform(-2, 2, origin.shape).astype(np.float32)
    step(origin=origin, axis=[[2, -1, 3], [-3, 4, 0]], displacement=rng.uniform(-.4, .4, shape),
         speed=rng.uniform(-1, 1, shape), other_position=other, rest_length=[.625, 1.25],
         cable_stiffness=[1.75, 2.25], mass=rng.uniform(.5, 3, shape), stiffness=[2, 3],
         damping=.375, lower=-.5, upper=.625, dt=.1875)


@pytest.mark.parametrize('other', [[0, 0, 0], [.25, .5, 0], [0, 3, 4], [2, -3, 6]])
def test_slack_and_lateral_reaction(step, other):
    result = step(origin=0, axis=[-3, 0, 0], displacement=0, speed=0,
                  other_position=np.array([other], np.float32), rest_length=1, cable_stiffness=2,
                  mass=2, stiffness=4, damping=.5, lower=-2, upper=2, dt=.125)
    slack = np.linalg.norm(other) <= 1
    if slack or other[0] == 0:
        np.testing.assert_array_equal(result.velocity, 0)
    if slack:
        np.testing.assert_array_equal(result.support_reaction, 0)


@pytest.mark.parametrize('side', [-1, 1])
def test_exact_tail_and_inward(step, side):
    distance = np.zeros(129, np.float32)
    distance[1] = -side
    speed = np.full_like(distance, side)
    other = np.zeros((129, 3), np.float32)
    other[-1, 0] = 3 * side
    result = step(origin=0, axis=[1, 0, 0], displacement=distance, speed=speed,
                  other_position=other, rest_length=2, cable_stiffness=2,
                  mass=1, stiffness=0, damping=0, lower=-1, upper=1, dt=.5)
    np.testing.assert_array_equal(result.limit, side * (np.arange(129) == 128))
    np.testing.assert_array_equal(result.released, np.arange(129) == 1)
    np.testing.assert_array_equal(result.speed[[1, -1]], [side, 0])
    np.testing.assert_array_equal(speed[-1], side)


def test_rebind_last_environment(step):
    other = np.zeros((129, 3), np.float32)
    for target, limit in ((5, 1), (-5, -1), (0, 0)):
        other[-1, 1] = target
        result = step(origin=0, axis=[0, 1, 0], displacement=0, speed=0, other_position=other,
                      rest_length=1, cable_stiffness=3, mass=1, stiffness=2, damping=0,
                      lower=-.5, upper=.5, dt=.25)
        np.testing.assert_array_equal(result.limit, limit * (np.arange(129) == 128))
        np.testing.assert_array_equal(result.support_reaction[:-1], 0)
