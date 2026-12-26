"""Independent layer-by-layer integration and angular dynamics checks.

The kernel cases run two-frame drum histories through NKI and compiled trn2 simulation.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_layered_spool.reference import run
from neuron_sim.cable.supports.cable_layered_spool.reference import run as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype
    assert np.isfinite(actual).all()
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert ratio.max() <= 1, ratio.max()


def reference_reference(angle, speed, drive, tension, core, width, diameter, layers, inertia, dt):
    span = math.tau * math.floor(width / diameter)
    radii = [core + diameter / 2 + index * diameter for index in range(int(layers))]
    seams = [span * index for index in range(1, len(radii) + 1)]

    def index(position):
        return sum(position >= seam for seam in seams[:-1])

    def length(position):
        return math.fsum(radius * max(0, min(position, seam) - start)
                         for radius, start, seam in zip(radii, [0, *seams[:-1]], seams, strict=True))

    load = -radii[index(angle)] * tension
    velocity = speed + (drive + load) / inertia * dt
    end = angle + velocity * dt
    near = any(abs(point - seam) < 16 * np.finfo(np.float32).eps * (1 + seam)
               for point in (angle, end) for seam in [0, *seams])
    if dt and (end <= 0 or end >= seams[-1]):
        velocity = 0
    end = min(max(end, 0), seams[-1])
    layer = index(end)
    return end, velocity, layer, end / span - layer, radii[layer], length(end), length(angle) - length(end), load, near


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_drums(dtype, nenv):
    rng = np.random.default_rng(34034)
    shape = (nenv, 3)
    width = np.array([0.09, 0.33, 0.71], dtype=dtype)
    diameter = np.array([0.0625, 0.1, 0.125], dtype=dtype)
    layers = np.array([1, 4, 6])
    capacity = math.tau * np.array([1, 12, 30])
    args = [(rng.uniform(0.01, 0.99, shape) * capacity).astype(dtype),
            rng.uniform(-300, 300, shape).astype(dtype), rng.uniform(-5, 5, shape).astype(dtype),
            rng.uniform(0, 10, shape).astype(dtype), rng.uniform(0.1, 0.9, (nenv, 1)).astype(dtype),
            width, diameter, layers, rng.uniform(0.5, 2, shape).astype(dtype), dtype(0.25)]
    before = [np.copy(value) for value in args]
    result = run(*args)
    for value, original in zip(args, before, strict=True):
        np.testing.assert_array_equal(value, original)
    inputs = np.broadcast_arrays(*args)
    expected = np.array([reference_reference(*(float(value[point]) for value in inputs))
                         for point in np.ndindex(shape)]).reshape(*shape, -1)
    if dtype == np.float32:
        near = expected[..., -1]
        assert not near.any()
    for field, actual, target in zip(result._fields, result, expected[..., :-1].transpose(2, 0, 1), strict=True):
        if field == 'layer':
            np.testing.assert_array_equal(actual, target.astype(np.int64), strict=True)
        elif field == 'actual_change':
            check(actual, target, dtype, expected[..., 5] * 2 + target)
        else:
            check(actual, target, dtype)
    assert (result.wound_length >= 0).all()
    assert ((result.progress >= 0) & (result.progress <= 1)).all()


def test_seam_sides(dtype):
    span = 2 * math.tau
    angle = (span * (3 + np.linspace(-0.01, 0.01, 129))).astype(dtype)
    result = run(angle, 0, 0, 2, 1, 0.7, 0.25, 5, 1, 0)
    near = np.abs(angle.astype(np.float64) - 3 * span) < 16 * np.finfo(dtype).eps * (1 + 3 * span)
    assert near.sum() <= 0.01 * angle.size
    expected = np.where(angle.astype(np.float64) < 3 * span, 2, 3)
    np.testing.assert_array_equal(result.layer[~near], expected[~near])
    assert np.isin(result.layer[near], [2, 3]).all()
    check(result.progress, angle.astype(np.float64) / span - result.layer, dtype)
    check(result.radius, 1.125 + 0.25 * result.layer, dtype)
    check(result.load_torque, -2.25 - 0.5 * result.layer, dtype)
    np.testing.assert_array_equal(result.actual_change, np.zeros_like(angle))
    np.testing.assert_array_equal(result.angle, angle)


def test_exact_seam_unwinds_on_inner_layer():
    angle = np.array([2 * math.tau])
    still = run(angle, 0, 0, 0, 1, 0.5, 0.25, 3, 1, 1)
    np.testing.assert_array_equal(still.layer, [1])
    np.testing.assert_array_equal(still.progress, [0])
    release = run(angle, -1, 0, 0, 1, 0.5, 0.25, 3, 1, 1)
    np.testing.assert_array_equal(release.actual_change, [1.125])
    np.testing.assert_array_equal(release.layer, [0])


def test_loaded_reversal(dtype):
    angle = np.array([6], dtype=dtype)
    drum = (2, 0.25, 0.5, 0.5, 3, 1, 1)
    wound = run(angle, 0, 2, *drum)
    np.testing.assert_array_equal(wound.load_torque, [-1])
    np.testing.assert_array_equal(wound.angle, [7])
    np.testing.assert_array_equal(wound.layer, [1])
    released = run(wound.angle, wound.angular_velocity, 0, *drum)
    np.testing.assert_array_equal(released.load_torque, [-2])
    np.testing.assert_array_equal(released.angular_velocity, [-1])
    np.testing.assert_array_equal(released.angle, angle)
    distance = (math.tau - 6) / 2 + 7 - math.tau
    check(wound.actual_change, [-distance], dtype)
    check(released.actual_change, [distance], dtype)


@pytest.mark.parametrize('turns', [0.5, 1.75, 6, 8.5])
def test_round_trip(dtype, turns):
    start = np.array([math.tau * 0.5], dtype=dtype)
    speed = dtype(math.tau * turns)
    drum = (0, 0, 0.5, 0.625, 0.25, 5, 1, 1)
    forward = run(start, speed, *drum)
    backward = run(forward.angle, -speed, *drum)
    distance = math.tau * sum((0.625 + 0.25 * layer) * max(0, min(0.5 + turns, 2 * layer + 2) - max(0.5, 2 * layer))
                              for layer in range(5))
    check(forward.actual_change, [-distance], dtype)
    check(backward.actual_change, [distance], dtype)
    check(backward.angle, start, dtype)
    check(backward.wound_length, [math.pi * 0.625], dtype)
    np.testing.assert_array_equal(forward.load_torque, [0])


def test_hard_stops_and_restart(dtype):
    drum = (1, 0.5, 0.25, 3, 2, 0.5)
    step = run(np.array([2, 3], dtype=dtype), [-100, 100], 0, 0, *drum)
    capacity = 6 * math.tau
    total = 2 * math.tau * (1.125 + 1.375 + 1.625)
    check(step.angle, [0, capacity], dtype)
    check(step.wound_length, [0, total], dtype)
    check(step.actual_change, [2.25, 3.375 - total], dtype)
    np.testing.assert_array_equal(step.layer, [0, 2])
    np.testing.assert_array_equal(step.progress, [0, 1])
    np.testing.assert_array_equal(step.angular_velocity, [0, 0])
    assert step.wound_length[0] == 0
    held = run(step.angle, step.angular_velocity, [0, 8], 2, *drum)
    np.testing.assert_array_equal(held.angle, step.angle)
    np.testing.assert_array_equal(held.actual_change, [0, 0])
    np.testing.assert_array_equal(held.angular_velocity, [0, 0])
    restart = run(held.angle, held.angular_velocity, [4, 0], 2, *drum)
    np.testing.assert_array_equal(restart.load_torque, [-2.25, -3.25])
    np.testing.assert_array_equal(restart.angular_velocity, [0.4375, -0.8125])
    check(restart.actual_change, [-0.21875 * 1.125, 0.40625 * 1.625], dtype)


@pytest.mark.parametrize(('field', 'value'), [('angle', -1), ('angle', 100), ('width', 0.1), ('diameter', 0),
                                             ('layers', 1.5), ('inertia', 0), ('tension', -1), ('dt', np.nan)])
def test_invalid_input(field, value):
    args = dict(angle=1, angular_velocity=0, drive_torque=1, tension=0, core_radius=1,
                width=0.5, diameter=0.25, layers=2, inertia=1, dt=1)
    args[field] = value
    args['angle'] = np.array([args['angle']], dtype=np.float64)
    with pytest.raises(ValueError):
        run(**args)


def _compiled(args, folder, monkeypatch):
    from neuron_sim.cable.supports.cable_layered_spool import kernel as spool

    from tests.support import compiled

    data = spool._pack(*args)
    kernel = spool.build(data.angle[0].size)
    chunks = []
    for batch, inputs in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        count = min(128, data.nenv - batch * 128)
        for name, value in zip(kernel.writes, outputs, strict=True):
            assert value.shape == inputs[0].shape
            assert value.dtype == (np.int32 if name == 'layer' else np.float32)
        if count < 128:
            for value, first in zip(outputs, chunks[0] if chunks else outputs, strict=True):
                np.testing.assert_array_equal(value[count:], np.broadcast_to(first[0], value[count:].shape))
        chunks.append(outputs)
    fields = [np.concatenate(parts)[:data.nenv].reshape(data.angle.shape) for parts in zip(*chunks, strict=True)]
    fields[2] = fields[2].astype(np.int64)
    return spool.CableLayeredSpool(*fields)


def _check(actual, expected):
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        if name == 'layer':
            np.testing.assert_array_equal(got, want)
            continue
        target = want.astype(np.float64)
        scale = np.abs(target) + 1
        if name == 'actual_change':
            wound = expected.wound_length.astype(np.float64)
            scale = 1 + wound + np.abs(wound + target)
        error = np.abs(got - target)
        ratio = error / (16 * np.finfo(np.float32).eps * scale)
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))


def _inputs(case):
    if case == 'reverse':
        return (np.array([6], np.float32), 0, 2, 2, .25, .5, .5, 3, 1, 1), 0
    if case == 'cross':
        return (np.array([[2, 52]], np.float32), [47, -45], 0, 0, .5, .625, .25, 5, 1, 1), [-94, 90]
    if case == 'limits':
        return (np.array([[1, 17]], np.float32), [-5, 5], 0, 0, .25, .5, .5, 3, 1, 1), [2, -2]
    if case == 'turns':
        return (np.array([[54, 40, 10]], np.float32), 1, 0, 1, .25, [.9, .63, .21], [.1, .09, .21], 3, 1, .5), -1
    if case == 'seam':
        angle = np.linspace(2.99, 3.01, 129, dtype=np.float32) * np.float32(4 * np.pi)
        return (angle, -1, 0, 2, 1, .7, .25, 5, 1, 0), 3
    nenv = int(case)
    rng = np.random.default_rng(134 + nenv)
    shape = (nenv, 3)
    angle = rng.uniform(.1, .9, shape).astype(np.float32) * np.array([6, 72, 180], np.float32)
    return (angle, rng.uniform(-60, 60, shape), rng.uniform(-5, 5, shape), rng.uniform(0, 10, shape),
            rng.uniform(.1, .9, (nenv, 1)), [.09, .33, .71], [.0625, .1, .125], [1, 4, 6],
            rng.uniform(.5, 2, shape), .25), rng.uniform(-10, 10, shape)


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['reverse', 'cross', 'limits', 'turns', 'seam', '7', '129'])
def test_history(backend, case, tmp_path, monkeypatch):
    from neuron_sim.cable.supports.cable_layered_spool import kernel as spool

    inputs, next_drive = _inputs(case)
    expected_inputs = inputs
    for step in range(2):
        expected = reference(*expected_inputs)
        actual = spool.run(*inputs) if backend == 'nki' else _compiled(inputs, tmp_path / str(step), monkeypatch)
        _check(actual, expected)
        if case == 'reverse':
            assert actual.angular_velocity.item() == (1, -1)[step]
            assert actual.load_torque.item() == (-1, -2)[step]
        elif case == 'cross':
            np.testing.assert_array_equal(actual.layer, [[3, 0]] if not step else [[0, 4]])
        elif case == 'turns':
            np.testing.assert_array_equal(actual.layer, [[0, 1, 1]])
        elif case == 'limits':
            np.testing.assert_array_equal(actual.angular_velocity, [[2, -2]] if step else [[0, 0]])
            if not step:
                np.testing.assert_array_equal(actual.progress, [[0, 1]])
        elif case == 'seam':
            seam = np.float32(12 * np.pi)
            near = np.abs(inputs[0] - seam) < 16 * np.finfo(np.float32).eps * (1 + seam)
            assert near.sum() == 1 and near.sum() <= .01 * near.size
            np.testing.assert_array_equal(actual.angle, inputs[0])
            np.testing.assert_array_equal(actual.actual_change, np.zeros_like(inputs[0]))
            assert actual.layer[64] == 3 and actual.progress[64] == 0
        inputs = actual.angle, actual.angular_velocity, next_drive, *inputs[3:]
        expected_inputs = expected.angle, expected.angular_velocity, next_drive, *expected_inputs[3:]
