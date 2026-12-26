"""Analytic cable responses and independent node-by-node inertia solves."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_added_mass.reference import run
from neuron_sim.cable.core.cable_added_mass import reference as numpy_ref
from tests.support import compiled

CASES = ('axial', 'transverse', 'bend', 'shared', 'zero_density', 'fixed', 'dynamic', 'degenerate', 'tail')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, reference, dtype, magnitude=None):
    assert actual.dtype == dtype
    reference = np.asarray(reference, dtype=np.float64)
    assert actual.shape == reference.shape
    scale = np.abs(reference) if magnitude is None else magnitude
    ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert ratio.max() <= 1


@pytest.mark.parametrize('force, flow, acceleration, reaction', [
    ([6, 0, 0], [-5, 0, 0], [3, 0, 0], [0, 0, 0]),
    ([0, 12, -6], [0, 0, 0], [0, 2, -1], [0, 8, -4]),
    ([0, 0, 0], [0, 3, -6], [0, 2, -4], [0, -4, 8]),
    ([4, 2, -4], [2, 1, -2], [2, 1, -2], [0, 0, 0]),
])
def test_single_segment(dtype, force, flow, acceleration, reaction):
    position = np.array([[[0, 0, 0], [4, 0, 0]]], dtype=dtype)
    velocity = np.full_like(position, [1, -2, 3])
    result = run(position, velocity, np.array([[1, 0]]), 2, force, flow, 8, .5, .5, .25)
    np.testing.assert_array_equal(result.added_mass, [[np.diag([0, 4, 4])] * 2])
    check(result.acceleration, [[acceleration] * 2], dtype)
    check(result.fluid_reaction, [[reaction] * 2], dtype)
    expected = velocity + .25 * np.array(acceleration)
    check(result.velocity, expected, dtype)
    check(result.position, position + .25 * expected, dtype)


@pytest.mark.parametrize('density, area, immersion, enabled, length', [
    (0, 1, 1, True, 2), (1, 0, 1, True, 2), (1, 1, 0, True, 2),
    (1, 1, 1, False, 2), (1, 1, 1, True, 0),
])
def test_no_fluid_response(dtype, density, area, immersion, enabled, length):
    position = np.array([[[0, 0, 0], [length, 0, 0]]], dtype=dtype)
    velocity = np.ones_like(position)
    with np.errstate(all='raise'):
        result = run(position, velocity, np.array([[0, 1]]), [3, 2], [6, -6, 0], [2, 4, 8],
                     density, area, immersion, .5, enabled=enabled)
    np.testing.assert_array_equal(result.added_mass, 0)
    np.testing.assert_array_equal(result.fluid_reaction, 0)
    np.testing.assert_array_equal(result.acceleration, [[[2, -2, 0], [3, -3, 0]]])
    expected = np.array([[[2, 0, 1], [2.5, -.5, 1]]])
    np.testing.assert_array_equal(result.velocity, expected)
    np.testing.assert_array_equal(result.position, position + .5 * expected)


def test_fixed_and_zero_step(dtype):
    position = np.array([[[0, 0, 0], [0, 2, 0]]], dtype=dtype)
    velocity = np.full_like(position, [-1, 2, 3])
    with np.errstate(all='raise'):
        result = run(position, velocity, np.array([[0, 1]]), [0, 2], [2, 6, 0], [1, -2, 4],
                     2, 1, 1, [.25, 0], fixed=[True, False])
    np.testing.assert_array_equal(result.position, position)
    np.testing.assert_array_equal(result.velocity, velocity)
    np.testing.assert_array_equal(result.acceleration[:, 0], 0)
    check(result.acceleration[:, 1], [[1, 3, 2]], dtype)
    np.testing.assert_array_equal(result.fluid_reaction, [[[-2, 0, -8], [0, 0, -4]]])


def reference(points, edges, mass, force, flow, density, area, immersion, enabled, fixed):
    inertia = np.zeros((*points.shape, 3))
    magnitude = np.zeros_like(inertia)
    acceleration = np.zeros_like(points, dtype=np.float64)
    reaction = np.zeros_like(acceleration)
    reaction_scale = np.zeros_like(acceleration)
    for env, nodes in enumerate(points.astype(np.float64)):
        for edge, (start, end) in enumerate(edges):
            delta = nodes[end] - nodes[start]
            length = np.linalg.norm(delta)
            if not enabled[env, edge] or not length:
                continue
            cross = np.cross(delta, np.eye(3))
            weight = float(density[env, 0]) * float(area[edge]) * float(immersion[env, edge])
            block = weight * (cross.T @ cross) / (2 * length)
            for node in (start, end):
                inertia[env, node] += block
                magnitude[env, node] += abs(block)
        for node, block in enumerate(inertia[env]):
            if not fixed[env, node]:
                rhs = force[env, node] + block @ flow[env, node]
                acceleration[env, node] = np.linalg.solve(np.eye(3) * mass[node] + block, rhs)
            reaction[env, node] = block @ acceleration[env, node] - block @ flow[env, node]
            reaction_scale[env, node] = abs(block) @ (abs(acceleration[env, node]) + abs(flow[env, node]))
    return inertia, magnitude, acceleration, reaction, reaction_scale


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotated_branch_steps(dtype, nenv):
    rng = np.random.default_rng(44044)
    rotation, _ = np.linalg.qr(rng.normal(size=(nenv, 3, 3)))
    rotation[:, :, 2] = np.cross(rotation[:, :, 0], rotation[:, :, 1])
    points = np.array([[0, 0, 0], [1, 2, 0], [2, 2, 1], [1, 1, 2], [3, 1, 0]])
    edges = np.array([[1, 2], [0, 1], [3, 1], [2, 4]])
    position = (points @ rotation).astype(dtype)
    velocity = (rng.normal(size=points.shape) @ rotation).astype(dtype)
    mass = np.array([2, 3, 1.5, 2.5, 1], dtype=dtype)
    area = np.array([.4, .25, .3, .5], dtype=dtype)
    density = rng.uniform(1, 3, (nenv, 1)).astype(dtype)
    dt = rng.uniform(.02, .1, (nenv, 1)).astype(dtype)
    fixed = np.zeros((nenv, 5), dtype=bool)
    fixed[::2, 0] = True
    for frame in range(3):
        force = (rng.normal(size=points.shape) @ rotation).astype(dtype)
        flow = (rng.normal(size=points.shape) @ rotation).astype(dtype)
        immersion = rng.uniform(.1, 1, (nenv, 4)).astype(dtype)
        enabled = np.ones_like(immersion, dtype=bool)
        enabled[1::2, frame] = False
        enabled[-1, 3] = frame != 1
        args = (position, edges, mass, force, flow, density, area, immersion, enabled, fixed)
        inertia, magnitude, acceleration, reaction, scale = reference(*args)
        next_velocity = velocity + dt[..., None] * acceleration
        next_position = position + dt[..., None] * next_velocity
        next_position[fixed] = position[fixed]
        original = position.copy(), velocity.copy()
        result = run(position, velocity, edges, mass, force, flow, density, area, immersion, dt, fixed, enabled)
        np.testing.assert_array_equal(position, original[0])
        np.testing.assert_array_equal(velocity, original[1])
        np.testing.assert_array_equal(result.position[fixed], position[fixed])
        np.testing.assert_array_equal(result.velocity[fixed], velocity[fixed])
        np.testing.assert_array_equal(result.acceleration[fixed], 0)
        check(result.added_mass, inertia, dtype, magnitude)
        check(result.acceleration, acceleration, dtype)
        check(result.fluid_reaction, reaction, dtype, scale)
        check(result.velocity, next_velocity, dtype)
        check(result.position, next_position, dtype)
        position, velocity = result.position, result.velocity


def _inputs(case):
    nenv = {'tail': 129, 'dynamic': 7, 'shared': 5}.get(case, 1)
    points = [[0, 0, 0], [4, 0, 0]]
    edges = [[0, 1]]
    if case in ('bend', 'shared', 'dynamic', 'tail'):
        points = [[0, 0, 0], [1, 2, 0], [2, 2, 1], [1, 1, 2], [3, 1, 0]]
        edges = [[0, 1], [1, 2], [2, 3], [3, 4]] if case == 'bend' else [[1, 2], [0, 1], [3, 1], [2, 4]]
    if case == 'degenerate':
        points[1] = points[0]
    rng = np.random.default_rng(144)
    shape = (nenv, len(points), 3)
    position = np.broadcast_to(np.array(points, np.float32), shape).copy()
    velocity = rng.normal(size=shape).astype(np.float32)
    force = rng.normal(size=shape).astype(np.float32)
    flow = rng.normal(size=shape).astype(np.float32)
    mass = np.full(shape[:2], 2, np.float32)
    fixed = np.zeros_like(mass, bool)
    step = np.full_like(mass, .125)
    immersion = np.full((nenv, len(edges)), .5, np.float32)
    enabled = np.ones_like(immersion, bool)
    density, area = 2, .5
    if case in ('axial', 'transverse'):
        density = 8
        force[:] = [6, 0, 0] if case == 'axial' else [0, 12, -6]
        flow[:] = [-5, 0, 0] if case == 'axial' else 0
    if case == 'zero_density':
        density = 0
    if case == 'fixed':
        fixed[:, 0] = True
        mass[:, 0] = 0
        step[:, 1] = -0.
        velocity[:, 0, 1] = -0.
    if case in ('dynamic', 'tail'):
        position += rng.uniform(-.25, .25, shape).astype(np.float32)
        enabled[:] = rng.random(enabled.shape) > .2
        immersion[:] = rng.random(immersion.shape)
        immersion[::3, 0] = 0
        fixed[::2, 0] = True
        step[1::3, 2] = 0
        mass[:] = rng.uniform(1, 4, mass.shape)
        density = rng.uniform(1, 3, (nenv, 1)).astype(np.float32)
        area = [.4, .25, .3, .5]
    return (position, velocity, np.array(edges), mass, force, flow, density, area, immersion, step, fixed, enabled)


def _check(actual, expected, args):
    fixed = args[10]
    frozen = fixed | (args[9] == 0)
    dry = ~np.any(expected.added_mass, axis=(-2, -1))
    for name in expected._fields:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        assert np.isfinite(got).all() and np.isfinite(ref).all()
        if name in ('position', 'velocity'):
            exact = frozen
        elif name == 'acceleration':
            exact = fixed
        else:
            exact = dry
        np.testing.assert_array_equal(got[exact].view(np.uint32), ref[exact].view(np.uint32))
        scale = np.abs(ref.astype(np.float64))
        if name == 'fluid_reaction':
            scale = (abs(expected.added_mass.astype(np.float64)) @ (
                abs(expected.acceleration.astype(np.float64)) + abs(args[5].astype(np.float64)))[..., None])[..., 0]
        error = np.abs(got.astype(np.float64) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.cable.core.cable_added_mass import kernel as device

    args = _inputs(case)
    expected = numpy_ref.run(*args)
    actual = device.run(*args)
    _check(actual, expected, args)
    if case in ('axial', 'transverse'):
        np.testing.assert_array_equal(actual.added_mass, [[np.diag([0, 4, 4])] * 2])
        if case == 'axial':
            np.testing.assert_array_equal(actual.fluid_reaction, 0)


@pytest.mark.simulator
def test_nki_reuse():
    from neuron_sim.cable.core.cable_added_mass import kernel as device

    args = list(_inputs('dynamic'))
    kernel = device.build(args[0].shape[1], args[2], G=2)
    for _ in range(2):
        expected = numpy_ref.run(*args)
        actual = kernel.simulate(device._pack(*args))
        _check(actual, expected, args)
        args[:2] = expected.position, expected.velocity
        args[5] = -args[5]
        args[8] = 1 - args[8]
        args[11] = ~args[11]


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path):
    from neuron_sim.cable.core.cable_added_mass import kernel as device

    compiler = compiled.fresh()
    args = _inputs(case)
    expected = numpy_ref.run(*args)
    kernel = device.build(args[0].shape[1], args[2])
    data = device._pack(*args)
    batches = []
    for index, inputs in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        for output, ref in zip(outputs, expected, strict=True):
            assert output.shape == (128, 1, ref.shape[1], np.prod(ref.shape[2:]))
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    actual = device.CableAddedMass(*(np.concatenate(parts)[:data.nenv].reshape(ref.shape)
                                     for parts, ref in zip(zip(*batches, strict=True), expected, strict=True)))
    _check(actual, expected, args)
