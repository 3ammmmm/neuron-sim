"""Closed forms and independent line quadrature for centerline buoyancy, then float32 cable buoyancy on NKI and compiler-simulated trn2 programs."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_buoyancy import reference as numpy_ref
from neuron_sim.cable.core.cable_buoyancy.reference import run
from tests.support.compiled import namespace


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('level, fraction, loads', [
    (-3, 0, [0, 0]),
    (-2, 0, [0, 0]),
    (-1, 0.25, [35, 5]),
    (0, 0.5, [60, 20]),
    (2, 1, [80, 80]),
    (3, 1, [80, 80]),
])
def test_inclined(dtype, reverse, level, fraction, loads):
    position = np.array([[[0, 1, -2], [3, 1, 2]]], dtype=dtype)
    edges = np.array([[1, 0] if reverse else [0, 1]])
    result = run(position, edges, level, [0, 0, -8], 2, 2, [True, False])
    interval = [1 - fraction, 1] if reverse and fraction else [0, fraction]
    center = [1.5 * fraction, 1, -2 + 2 * fraction] if fraction else [0, 0, 0]
    np.testing.assert_array_equal(result.submerged_interval, [[interval]])
    np.testing.assert_array_equal(result.displaced_volume, [[10 * fraction]])
    np.testing.assert_array_equal(result.center_of_buoyancy, [[center]])
    np.testing.assert_array_equal(result.edge_force, [[[0, 0, sum(loads)]]])
    np.testing.assert_array_equal(result.node_force, [[[0, 0, loads[0]], [0, 0, loads[1]]]])
    np.testing.assert_array_equal(result.support_reaction, [[[0, 0, -loads[0]], [0, 0, 0]]])
    moment = np.cross(position, result.node_force).sum(axis=1)
    np.testing.assert_array_equal(moment, [[160 * fraction, -240 * fraction**2, 0]])


@pytest.mark.parametrize('height', [-1, 0, 1])
def test_parallel_and_collapsed(dtype, height):
    position = np.array([[[0, 0, height], [0, 4, height], [0, 4, height]]], dtype=dtype)
    with np.errstate(all='raise'):
        result = run(position, np.array([[0, 1], [1, 2]]), 0, [0, 0, -2], 3, 1, True)
    wet = int(height < 0)
    np.testing.assert_array_equal(result.submerged_interval, [[[0, wet], [0, 0]]])
    np.testing.assert_array_equal(result.displaced_volume, [[4 * wet, 0]])
    np.testing.assert_array_equal(result.center_of_buoyancy, [[[0, 2 * wet, -wet], [0, 0, 0]]])
    np.testing.assert_array_equal(result.edge_force, [[[0, 0, 24 * wet], [0, 0, 0]]])
    np.testing.assert_array_equal(result.node_force, [[[0, 0, 12 * wet], [0, 0, 12 * wet], [0, 0, 0]]])
    np.testing.assert_array_equal(result.support_reaction, -result.node_force)


def test_shared_support(dtype):
    position = np.array([[[-2, 0, -1], [0, 0, -1], [0, 0, 3], [0, 2, -1]]], dtype=dtype)
    edges = np.array([[2, 1], [0, 1], [1, 3]])
    result = run(position, edges, 0, [0, 0, -8], 1, [2, 1, 3], [False, True, False, False])
    np.testing.assert_array_equal(result.node_force[0, :, 2], [8, 46, 2, 24])
    np.testing.assert_array_equal(result.support_reaction[0, :, 2], [0, -46, 0, 0])


def test_zero_parameters(dtype):
    position = np.tile(np.array([[[0, 0, -1], [2, 0, -1]]], dtype=dtype), (3, 1, 1))
    gravity = [[0, 0, -1], [0, 0, -1], [0, 0, 0]]
    result = run(position, np.array([[0, 1]]), 0, gravity, [1, 0, 1], [[0], [1], [1]], True)
    np.testing.assert_array_equal(result.displaced_volume, [[0], [2], [2]])
    for force in (result.edge_force, result.node_force, result.support_reaction):
        np.testing.assert_array_equal(force, 0)


def _integrate(position, edges, level, gravity, density, area):
    interval = np.zeros((len(edges), 2))
    volume = np.zeros(len(edges))
    center = np.zeros((len(edges), 3))
    forces = np.zeros_like(center)
    nodes = np.zeros_like(position)
    moment = np.zeros(3)
    moment_scale = np.zeros(3)
    for edge, (start, end) in enumerate(edges):
        origin = position[start]
        delta = position[end] - origin
        length = np.linalg.norm(delta)
        if not length or min(origin[2], position[end, 2]) >= level:
            continue
        left, right = 0., 1.
        if max(origin[2], position[end, 2]) > level:
            cut = (level - origin[2]) / delta[2]
            if delta[2] > 0:
                right = cut
            else:
                left = cut
        interval[edge] = left, right
        for sample in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            param = left + (sample + 1) * (right - left) / 2
            point = origin + param * delta
            element = area[edge] * length * (right - left) / 2
            load = -gravity * density * element
            volume[edge] += element
            center[edge] += point / 2
            forces[edge] += load
            nodes[start] += (1 - param) * load
            nodes[end] += param * load
            moment += np.cross(point, load)
            products = np.abs(np.outer(point, load))
            moment_scale += (products + products.T)[[1, 2, 0], [2, 0, 1]]
    return interval, volume, center, forces, nodes, moment, moment_scale


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_line_integral(dtype, nenv):
    rng = np.random.default_rng(36036)
    edges = np.array([[3, 2], [0, 1], [3, 4], [2, 1], [5, 2]])
    position = rng.uniform(-1, 1, (nenv, 7, 3)).astype(dtype)
    level = rng.uniform(-0.5, 0.5, nenv).astype(dtype)
    gravity = rng.uniform(-4, 4, (nenv, 3)).astype(dtype)
    density = rng.uniform(0.5, 2, nenv).astype(dtype)
    area = rng.uniform(0.1, 1, (nenv, len(edges))).astype(dtype)
    fixed = rng.random((nenv, 7)) < 0.5
    result = run(position, edges, level, gravity, density, area, fixed)
    for field in result:
        assert field.dtype == dtype
    inputs = [value.astype(np.float64) for value in (position, level, gravity, density, area)]
    reference = [_integrate(points, edges, *params) for points, *params in zip(*inputs, strict=True)]
    interval, volume, center, forces, nodes, moment, scale = map(np.stack, zip(*reference, strict=True))

    def check(name, actual, expected, terms=None):
        assert actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if terms is None else terms))
        ratio = np.max(np.abs(actual - expected) / bound)
        assert ratio <= 1

    check('interval', result.submerged_interval, interval)
    check('volume', result.displaced_volume, volume)
    check('center', result.center_of_buoyancy, center)
    check('edge', result.edge_force, forces)
    check('node', result.node_force, nodes)
    check('reaction', result.support_reaction, np.where(fixed[..., None], -nodes, 0))
    np.testing.assert_array_equal(result.support_reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.support_reaction[~fixed], 0)
    np.testing.assert_array_equal(result.node_force[nodes == 0], 0)
    check('total', result.node_force.sum(axis=1), forces.sum(axis=1))
    check('moment', np.cross(position, result.node_force).sum(axis=1), moment, scale)


EDGES = np.array([[0, 1], [1, 2], [2, 1], [2, 3], [3, 4], [4, 5], [5, 0], [0, 0], [6, 1]])
POINTS = np.array([[0, 0, -2], [2, 1, -2], [4, 0, 1], [6, 0, 1], [6, 0, 1],
                   [0, 1, 0], [1, 2, 0], [4, 4, -3]], np.float32)
CASES = [('partial', 1, 0.), ('full', 7, 3.), ('dry', 3, -4.), ('surface', 5, 1.),
         ('parallel', 17, -2.), ('tail', 129, -.25)]


def inputs(case, nenv, level):
    position = np.tile(POINTS, (nenv, 1, 1))
    index = np.arange(nenv)
    position[:, 1, 0] += index * .01
    water = np.full(nenv, level, np.float32)
    if case == 'tail':
        water += np.linspace(-2, 2, nenv, dtype=np.float32)
        water[-1] = 2.5
    gravity = np.tile(np.array([.5, -1., -9.81], np.float32), (nenv, 1))
    gravity[:, 0] += index * .02
    density = np.linspace(997, 1020, nenv, dtype=np.float32)
    area = np.broadcast_to(np.array([1, 2, 2, 3, 4, 5, 6, 7, 0], np.float32) * .001, (nenv, len(EDGES))).copy()
    area[1::3, 0] = 0
    fixed = (index[:, None] + np.arange(len(POINTS))) % 3 == 1
    return position, water, gravity, density, area, fixed


def check(result, args):
    position, water, gravity, density, area, fixed = args
    reference = numpy_ref.run(position, EDGES, water, gravity, density, area, fixed)
    wet = reference.submerged_interval[..., 1] > 0
    np.testing.assert_array_equal(result.submerged_interval[..., 1] > 0, wet)
    np.testing.assert_array_equal(result.submerged_interval[..., 0] > 0, reference.submerged_interval[..., 0] > 0)
    np.testing.assert_array_equal(result.submerged_interval[..., 1] == 1, reference.submerged_interval[..., 1] == 1)
    np.testing.assert_array_equal(result.submerged_interval[~wet], 0)
    np.testing.assert_array_equal(result.center_of_buoyancy[~wet], 0)
    np.testing.assert_array_equal(result.support_reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.support_reaction[~fixed], 0)
    np.testing.assert_array_equal(result.node_force[:, -1], 0)
    for name in reference._fields:
        actual, expected = getattr(result, name), getattr(reference, name)
        assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
        assert np.isfinite(actual).all()
        empty = expected == 0
        if name in ('displaced_volume', 'edge_force', 'node_force', 'support_reaction'):
            np.testing.assert_array_equal(actual[empty], 0)
        error = np.abs(actual.astype(np.float64) - expected)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected.astype(np.float64)) + 1)
        ratio = error / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, actual[worst], expected[worst])


def compiled(kernel, data, folder):
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    tools = namespace()
    batches = []
    for index, batch in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = tools['compile_trn2'](kernel.function, *batch, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    fields = []
    for name, chunks in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        shape = getattr(data, name).shape
        fields.append(np.concatenate(chunks).reshape(-1, *shape[1:])[:data.nenv])
    return cable.CableBuoyancy(*fields)


@pytest.fixture(scope='module', params=CASES, ids=[case[0] for case in CASES])
def scenario(request):
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    args = inputs(*request.param)
    changed = (args[0], .375 - args[1], *args[2:])
    return cable.build(EDGES, len(POINTS)), (args, changed)


@pytest.mark.simulator
@pytest.mark.parametrize('state', [0, 1], ids=['initial', 'new-water'])
def test_nki(scenario, state):
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    kernel, states = scenario
    args = states[state]
    data = cable.prepare(args[0], len(EDGES), *args[1:])
    with patch.object(numpy_ref, 'run', side_effect=AssertionError('unexpected host reference')):
        result = kernel.simulate(data)
    check(result, args)


@pytest.mark.compiled
@pytest.mark.parametrize('state', [0, 1], ids=['initial', 'new-water'])
def test_trn2(scenario, state, tmp_path):
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    kernel, states = scenario
    args = states[state]
    data = cable.prepare(args[0], len(EDGES), *args[1:])
    check(compiled(kernel, data, tmp_path), args)


@pytest.mark.simulator
def test_nki_vertical_closed_form():
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    points = np.array([[[0, 0, -1], [0, 0, 3]]], np.float32)
    result = cable.run(points, np.array([[0, 1]]), 0, [0, 0, -2], 4, 2, [True, False])
    np.testing.assert_array_equal(result.submerged_interval, [[[0, .25]]])
    np.testing.assert_array_equal(result.displaced_volume, [[2]])
    np.testing.assert_array_equal(result.center_of_buoyancy, [[[0, 0, -.5]]])
    np.testing.assert_array_equal(result.node_force, [[[0, 0, 14], [0, 0, 2]]])
    np.testing.assert_array_equal(result.support_reaction, [[[0, 0, -14], [0, 0, 0]]])


@pytest.mark.simulator
def test_nki_large_batch():
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    args = inputs('tail', 2049, -.25)
    check(cable.run(args[0], EDGES, *args[1:]), args)


@pytest.mark.simulator
def test_nki_reuse_with_new_loads():
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    kernel = cable.build(EDGES, len(POINTS), G=2)
    args = inputs('tail', 257, .5)
    position, water, gravity, density, area, fixed = args
    changed = (position * .75, water - 1, -gravity, density * .5, area * 3, ~fixed)
    for frame in (args, changed):
        check(kernel.simulate(cable.prepare(frame[0], len(EDGES), *frame[1:])), frame)


@pytest.mark.simulator
@pytest.mark.parametrize('nodes', [0, 4])
def test_nki_no_edges(nodes):
    from neuron_sim.cable.core.cable_buoyancy import kernel as cable

    args = (np.zeros((3, nodes, 3), np.float32), np.empty((0, 2), np.int32), 1, [0, 0, -10], 1, 1, True)
    for actual, expected in zip(cable.run(*args), numpy_ref.run(*args), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
