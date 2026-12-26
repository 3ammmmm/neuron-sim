"""Analytic sliders and an independent residual-distance walk along the chain.

The kernel cases compare both execution levels against the float32 slider contract.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_sliding_mass.reference import run
from neuron_sim.cable.supports.cable_sliding_mass.reference import run as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def test_straight(dtype):
    position = np.array([[[0, 0, 0], [4, 0, 0]]], dtype=dtype)
    result = run(position, np.zeros_like(position), [[1]], -0.5, 2, [6, 8, -4], 0.5)
    np.testing.assert_array_equal(result.acceleration, [[3]])
    np.testing.assert_array_equal(result.relative_speed, [[1]])
    np.testing.assert_array_equal(result.arc_length, [[1.5]])
    np.testing.assert_array_equal(result.position, [[[1.5, 0, 0]]])
    np.testing.assert_array_equal(result.velocity, [[[1, 0, 0]]])
    np.testing.assert_array_equal(result.node_force, [[[0, 6, -3], [0, 2, -1]]])
    np.testing.assert_array_equal(result.stop_force, 0)


@pytest.mark.parametrize(('arc', 'speed', 'end', 'rate', 'load'), [
    (0.25, -2, 0, 0, -8), (1.5, 2, 2, 0, 8), (1, 2, 2, 0, 8),
    (0, 1, 0.5, 1, 0), (2, -1, 1.5, -1, 0), (0.25, -0.25, 0.125, -0.25, 0),
])
def test_limits(dtype, arc, speed, end, rate, load):
    position = np.array([[[0, 0, 0], [0, 2, 0]]], dtype=dtype)
    result = run(position, position + 1, [[arc]], speed, 2, 0, 0.5, fixed=True)
    np.testing.assert_array_equal(result.arc_length, [[end]])
    np.testing.assert_array_equal(result.relative_speed, [[rate]])
    np.testing.assert_array_equal(result.stopped, [[load != 0]])
    np.testing.assert_array_equal(result.velocity, [[[0, rate, 0]]])
    np.testing.assert_array_equal(result.node_force, [[[0, min(load, 0), 0], [0, max(load, 0), 0]]])


def test_moving_corner(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 2]]], dtype=dtype)
    velocity = np.array([[[9, 9, 9], [2, 4, 0], [4, 0, 2], [0, 4, 6]]], dtype=dtype)
    result = run(position, velocity, [[0.5, 3]], [2, -2.5], 2, [[1, 4, 0], [0, -2, 0]], 1,
                 fixed=[True, False, False, False])
    np.testing.assert_array_equal(result.segment, [[0, 2]])
    np.testing.assert_array_equal(result.next_segment, [[2, 0]])
    np.testing.assert_array_equal(result.cable_velocity, [[[1, 2, 0], [2, 2, 4]]])
    np.testing.assert_array_equal(result.velocity, [[[2, 2, 6.5], [-1.5, 2, 0]]])
    np.testing.assert_array_equal(result.node_force, [[[0, 2, 0], [0, 2, 0], [0, -1, 0], [0, -1, 0]]])
    again = run(position, velocity, result.arc_length, result.relative_speed, 2, 0, 0.5, fixed=True)
    np.testing.assert_array_equal(again.node_force, [[[-10, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 10]]])
    np.testing.assert_array_equal(again.arc_length, [[4, 0]])


def test_zero_segments_and_zero_step(dtype):
    position = np.zeros((2, 6, 3), dtype=dtype)
    position[0, :, 0] = [0, 0, 1, 1, 3, 3]
    with np.errstate(all='raise'):
        result = run(position, position + 2, [[0, 1, 3], [0, 1, 3]], [-1, 2, 1], 1, [3, 4, 0], [[0], [1]])
    np.testing.assert_array_equal(result.segment, [[1, 3, 3], [-1, -1, -1]])
    np.testing.assert_array_equal(result.next_segment, result.segment)
    np.testing.assert_array_equal(result.fraction, [[0, 0, 1], [0, 0, 0]])
    np.testing.assert_array_equal(result.arc_length, [[0, 1, 3], [0, 0, 0]])
    np.testing.assert_array_equal(result.relative_speed, [[-1, 2, 1], [0, 0, 0]])
    np.testing.assert_array_equal(result.stopped, False)
    np.testing.assert_array_equal(result.node_force[0, :, 1], [0, 4, 0, 4, 4, 0])
    for field in result:
        if field.dtype == dtype:
            np.testing.assert_array_equal(field[1], 0)


def test_shared_load_and_corner_stop(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 1, 0]]], dtype=dtype)
    result = run(position, np.zeros_like(position), [[0.5, 1, 2.5]], [2, 0, 0], [2, 1, 1],
                 [[2, 4, 8], [0, -6, 0], [4, 0, -2]], 1)
    np.testing.assert_array_equal(result.next_segment, [[1, 0, 1]])
    np.testing.assert_array_equal(result.stop_force, [[[0, 6, 0], [0, 0, 0], [0, 0, 0]]])
    np.testing.assert_array_equal(result.node_force, [[[0, 0, 6], [2, -2, 1], [2, 6, -1]]])


def walk(position, velocity, distance):
    remaining = distance
    for edge, (start, end) in enumerate(zip(position[:-1], position[1:], strict=True)):
        length = math.dist(start, end)
        if length == 0:
            continue
        sample = edge, min(remaining / length, 1), (end - start) / length
        if remaining < length:
            break
        remaining -= length
    edge, weight, tangent = sample
    point = position[edge] + weight * (position[edge + 1] - position[edge])
    transport = velocity[edge] + weight * (velocity[edge + 1] - velocity[edge])
    return edge, weight, tangent, point, transport


def reference_reference(position, velocity, arc, speed, mass, force, dt):
    total = sum(map(math.dist, position[:-1], position[1:]))
    loads = [[] for _ in position]
    samples = []
    for distance, rate, inertia, applied in zip(arc, speed, mass, force, strict=True):
        edge, weight, tangent, _, transport = walk(position, velocity, distance)
        acceleration = (applied / inertia) @ tangent
        rate += dt * acceleration
        target = distance + rate * dt
        stopped = target <= 0 or target >= total
        target = min(total, max(0, target))
        dest, fraction, direction, point, moving = walk(position, velocity, target)
        normal = np.cross(tangent, np.cross(applied, tangent))
        end = weight * normal
        start = normal - end
        loads[edge].append(start)
        loads[edge + 1].append(end)
        stop = np.zeros(3)
        if stopped:
            stop = direction * (rate / dt) * inertia
            loads[0 if rate < 0 else -1].append(stop)
            rate = 0
        samples.append((edge, weight, transport, acceleration, target, rate, dest, fraction, point,
                        moving + direction * rate, stopped, start, end, stop))
    node = np.array([sum(parts, np.zeros(3)) for parts in loads])
    scale = np.array([sum(map(abs, parts), np.zeros(3)) for parts in loads])
    return (*zip(*samples, strict=True), node, scale)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reconstruction(dtype, count):
    rng = np.random.default_rng(2201)
    directions = rng.normal(size=(count, 4, 3))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    position = np.zeros((count, 5, 3), dtype=dtype)
    position[:, 1:] = np.cumsum(directions * rng.uniform(0.9, 1.3, (count, 4, 1)), axis=1)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    fixed = rng.random(position.shape[:2]) < 0.25
    arc = rng.uniform(0.05, 3.55, (count, 8)).astype(dtype)
    speed = rng.uniform(-4, 4, arc.shape).astype(dtype)
    mass = rng.uniform(0.5, 2, arc.shape).astype(dtype)
    force = rng.uniform(-1, 1, (*arc.shape, 3)).astype(dtype)
    dt = rng.uniform(0.5, 1, (count, 1)).astype(dtype)
    result = run(position, velocity, arc, speed, mass, force, dt, fixed)
    inputs = position, np.where(fixed[..., None], 0, velocity), arc, speed, mass, force, dt[:, 0]
    rows = [reference_reference(*values) for values in zip(*(value.astype(float) for value in inputs), strict=True)]
    *expected, scale = map(np.stack, zip(*rows, strict=True))
    for name, actual, target in zip(result._fields, result, expected, strict=True):
        if name in ('segment', 'next_segment', 'stopped'):
            kind = np.bool_ if name == 'stopped' else np.int32
            np.testing.assert_array_equal(actual, target.astype(kind), strict=True)
            continue
        assert actual.shape == target.shape and actual.dtype == dtype
        bound = 16 * np.finfo(dtype).eps * (1 + (scale if name == 'node_force' else abs(target)))
        ratio = abs(actual - target) / bound
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        if name == 'node_force':
            np.testing.assert_array_equal(actual[scale == 0], 0)
        if name in ('relative_speed', 'stop_force'):
            np.testing.assert_array_equal(actual[target == 0], 0)


def _case(name):
    if name == 'near_arrival':
        position = np.array([[[0, 0, 0], [1, 0, 0]]], np.float32)
        short = 2. - 2.**-23
        force = [[2, 0, 0], [short, 0, 0], [-2, 0, 0], [-short, 0, 0]]
        return position, position, [[0, 0, 1, 1]], 0, 2, force, 1
    if name == 'arrival':
        position = np.array([[[0, 0, 0], [1, 0, 0]]], np.float32)
        return position, position, [[0, 1]], 0, 1, [[1, 0, 0], [-1, 0, 0]], 1
    if name == 'collapsed':
        position = np.full((1, 3, 3), 4, np.float32)
        return position, position, [[-1, 2]], [7, -2], [1, 2], [1, 2, 3], 1
    if name == 'empty_ends':
        position = np.zeros((1, 5, 3), np.float32)
        position[:, :, 1] = [0, 0, 2, 4, 4]
        return position, position + 1, [[0.25, 3.75]], [-4, 4], 2, [2, 0, 1], 0.5, True
    if name == 'diagonal':
        position = np.array([[[0, 0, 0], [3, 4, 0], [3, 4, -2]]], np.float32)
        return position, position + 1, [[2.5, 6]], [3, -2], 2, [[4, -3, 1], [2, 1, 0]], 1
    if name == 'straight':
        position = np.array([[[0, 0, 0], [4, 0, 0]]], np.float32)
        return position, position * 0, [[1]], -0.5, 2, [6, 8, -4], 0.5
    if name == 'knots':
        position = np.zeros((7, 6, 3), np.float32)
        position[:, :, 0] = [0, 0, 1, 1, 3, 3]
        position[-1] = [2, -1, 4]
        return position, position + 2, np.tile([0, 1, 3], (7, 1)), [-1, 2, 1], 1, [3, 4, 0], 0
    if name == 'oblique':
        rng = np.random.default_rng(122)
        position = np.zeros((129, 5, 3), np.float32)
        delta = rng.normal(size=(129, 4, 3))
        delta *= rng.uniform(0.9, 1.3, (129, 4, 1)) / np.linalg.norm(delta, axis=2, keepdims=True)
        position[:, 1:] = np.cumsum(delta, axis=1)
        velocity = rng.uniform(-1, 1, position.shape).astype(np.float32)
        arc = rng.uniform(0.05, 3.55, (129, 5)).astype(np.float32)
        return (position, velocity, arc, rng.uniform(-4, 4, arc.shape), rng.uniform(0.5, 2, arc.shape),
                rng.uniform(-1, 1, (*arc.shape, 3)), rng.uniform(0.5, 1, (129, 1)), rng.random((129, 5)) < 0.25)
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 2]]], np.float32)
    velocity = np.array([[[9, 9, 9], [2, 4, 0], [4, 0, 2], [0, 4, 6]]], np.float32)
    if name == 'cross':
        return position, velocity, [[0.5, 3]], [2, -2.5], 2, [[1, 4, 0], [0, -2, 0]], 1, [True, False, False, False]
    if name == 'brake':
        return position, velocity, [[0.5, 3, 2]], [5, -4, 2], [2, 1, 3], [0, 2, 0], 1, True
    if name == 'shared':
        return position, velocity, [[0.25, 0.5, 1.25]], 0, 1, [[0, 4, 8], [0, -6, 0], [4, 0, -2]], 1, True
    if name == 'mixed_dt':
        return position, velocity, [[0, 4, 1]], [-2, 1, -2], 2, [0, 0, 0], [0, 0.5, 0.25]
    assert name == 'varying'
    position = np.repeat(position, 7, axis=0)
    position[:, 1:, 0] = np.arange(1, 8)[:, None] * 0.5
    return position, position + 1, np.tile([-1, 1.25, 9], (7, 1)), [1, 1, -1], 1, [0, 0, 0], 0.5


def _compiled(inputs, folder):
    from nki import _config

    from neuron_sim.cable.supports.cable_sliding_mass import kernel as cable
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    data = cable._pack(*inputs)
    kernel = cable.build(data.node_position.shape[1], data.arc_length.shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(artifacts),
                                                     simulate_compiled=True)
        size = Path(neff).stat().st_size
        stats = resources(artifacts)
        assert '--target trn2' in (artifacts / 'log-neuron-cc.txt').read_text()
        assert size > 0 and stats['instructions']['Vector'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    result = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        physical = np.concatenate(parts)[:data.nenv]
        assert physical.dtype == (np.int32 if host.dtype == bool else host.dtype)
        if host.dtype == bool:
            assert np.isin(physical, [0, 1]).all()
        result.append(physical.reshape(host.shape).astype(host.dtype, copy=False))
    return cable.SlidingMass(*result)


def _check(actual, expected):
    terms = np.zeros_like(expected.node_force, dtype=np.float64)
    env = np.arange(len(terms))[:, None]
    for edge, force in ((expected.segment, expected.force_start), (expected.segment + 1, expected.force_end),
                        (expected.next_segment + (expected.next_fraction == 1), expected.stop_force)):
        np.add.at(terms, (env, edge), np.abs(force.astype(np.float64)))
    worst = (0., '')
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype != np.float32:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(want).all() and np.isfinite(got).all(), name
        scale = terms if name == 'node_force' else np.abs(want.astype(np.float64))
        ratio = np.abs(got.astype(np.float64) - want) / ((1 + scale) * (16 * np.finfo(np.float32).eps))
        worst = max(worst, (float(ratio.max()), name))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        inactive = (terms == 0) if name == 'node_force' else (expected.segment == -1)
        np.testing.assert_array_equal(got[inactive], want[inactive], err_msg=name)
    np.testing.assert_array_equal(actual.stop_force[~expected.stopped], 0)
    np.testing.assert_array_equal(actual.relative_speed[expected.stopped], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['straight', 'cross', 'brake', 'shared', 'knots', 'varying', 'oblique',
                                  'arrival', 'near_arrival', 'collapsed', 'empty_ends', 'diagonal', 'mixed_dt'])
def test_sliders(level, case, tmp_path):
    from neuron_sim.cable.supports.cable_sliding_mass import kernel as cable
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(case)
    if level == 'nki':
        with simulator_only():
            result = cable.run(*inputs)
    else:
        result = _compiled(inputs, tmp_path)
    _check(result, reference(*inputs))
    if case == 'near_arrival':
        np.testing.assert_array_equal(result.stopped, [[True, False, True, False]])
        np.testing.assert_array_equal(result.arc_length, [[1, 1 - 2.**-24, 0, 2.**-24]])
    if case == 'cross':
        np.testing.assert_array_equal(result.segment, [[0, 2]])
        np.testing.assert_array_equal(result.next_segment, [[2, 0]])
    if case == 'knots':
        np.testing.assert_array_equal(result.segment[0], [1, 3, 3])
        np.testing.assert_array_equal(result.next_segment[-1], [-1, -1, -1])
        assert not result.stopped.any()
    if case in ('brake', 'shared'):
        np.testing.assert_array_equal(result.cable_velocity, 0)
        assert np.any(result.node_force)
