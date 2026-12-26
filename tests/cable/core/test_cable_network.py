"""Scalar branch replay and independent signed incidence assembly, then the same network trajectories through NKI and trn2 instruction simulation."""

import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_network import reference as numpy_ref
from neuron_sim.cable.core.cable_network.reference import run
from tests.support.compiled import fresh


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(name, actual, expected, scale=None, *, dtype=None):
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * float(np.finfo(dtype or actual.dtype).eps) * (1 + scale)
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


def replay(position, velocity, edges, rest, stiffness, damping):
    terms = np.zeros((*rest.shape, 2))
    direction = np.zeros((*rest.shape, 3))
    for env in range(len(position)):
        for branch, (start, end) in enumerate(edges):
            delta = position[env, end] - position[env, start]
            length = math.hypot(*delta)
            extension = length - rest[env, branch]
            if extension <= 0:
                continue
            relative = velocity[env, end] - velocity[env, start]
            rate = math.fsum(relative[axis] * delta[axis] for axis in range(3)) / length
            terms[env, branch] = stiffness[env, branch] * extension, damping[env, branch] * rate
            direction[env, branch] = delta / length
    tension = np.maximum(terms.sum(axis=-1), 0)
    return tension, direction, np.abs(terms).sum(axis=-1)


@pytest.mark.parametrize('pairs', [
    pytest.param([(1, 0), (0, 2), (3, 0)], id='Y'),
    pytest.param([(0, 1), (2, 0), (0, 3), (4, 0), (5, 0), (0, 6)], id='star'),
    pytest.param([(2, 3), (1, 2), (3, 0), (2, 4), (0, 1)], id='loop_spur'),
    pytest.param([(1, 0), (4, 5), (0, 2), (6, 4), (3, 0)], id='disconnected'),
    pytest.param([(1, 0), (0, 2), (0, 1), (3, 0)], id='parallel'),
])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_incidence(dtype, pairs, nenv):
    rng = np.random.default_rng(23023)
    edges = np.array(pairs)
    nnode = edges.max() + 2
    shape = (nenv, nnode, 3)
    position = rng.uniform(-1, 1, shape).astype(dtype)
    velocity = rng.uniform(-0.5, 0.5, shape).astype(dtype)
    external = rng.uniform(-1, 1, shape).astype(dtype)
    mass = rng.uniform(0.5, 3, shape[:2]).astype(dtype)
    fixed = rng.random(shape[:2]) < 0.25
    fixed[:, 0] = np.arange(nenv) % 2 == 0
    dt = rng.uniform(0.01, 0.1, (nenv, 1)).astype(dtype)
    rest, stiffness, damping = (rng.uniform(low, high, (nenv, len(edges))).astype(dtype)
                                for low, high in [(0.2, 1.2), (1, 4), (0.1, 1)])
    pos, vel = position.astype(float), velocity.astype(float)
    tension, direction, scale = replay(pos, vel, edges, rest, stiffness, damping)
    incidence = np.zeros((nnode, len(edges)))
    for column, (start, end) in enumerate(pairs):
        incidence[start, column] = 1
        incidence[end, column] = -1
    branch_force = tension[..., None] * direction
    force = incidence @ branch_force + external
    force_scale = np.abs(incidence) @ np.abs(branch_force) + np.abs(external.astype(float))
    support = np.where(fixed[..., None], force, 0)
    next_vel = vel + dt[..., None] * (force - support) / mass[..., None]
    next_pos = np.where(fixed[..., None], pos, pos + dt[..., None] * next_vel)
    for order in (np.arange(len(edges)), np.roll(np.arange(len(edges)), 1)):
        result = run(position, velocity, mass, edges[order], rest[:, order], stiffness[:, order],
                     damping[:, order], external, dt, fixed)
        assert all(field.dtype == dtype for field in result)
        reference_check('tension', result.tension, tension[:, order], scale[:, order])
        reference_check('force_start', result.force_start, branch_force[:, order])
        np.testing.assert_array_equal(result.force_end, -result.force_start)
        np.testing.assert_array_equal(result.tension[tension[:, order] == 0], 0)
        reference_check('node_force', result.node_force, force, force_scale)
        reference_check('support_load', result.support_load, support, np.where(fixed[..., None], force_scale, 0))
        np.testing.assert_array_equal(result.support_load, np.where(fixed[..., None], result.node_force, 0))
        np.testing.assert_array_equal(result.reaction, -result.support_load)
        reference_check('velocity', result.velocity, next_vel)
        reference_check('position', result.position, next_pos)
        np.testing.assert_array_equal(result.position[fixed], position[fixed])
        np.testing.assert_array_equal(result.velocity[fixed], velocity[fixed])
        internal = result.node_force.astype(float) - external
        reference_check('balance', internal.sum(axis=1), np.zeros((nenv, 3)), force_scale.sum(axis=1), dtype=dtype)


@pytest.mark.parametrize('fixed_center', [False, True])
def test_y_loads(dtype, fixed_center):
    position = np.array([[[0, 0, 0], [2, 0, 0], [0, 3, 0], [-2, 0, 0]]], dtype=dtype)
    velocity = np.zeros_like(position)
    velocity[0, 1] = [1, 4, 0]
    velocity[0, 2, 1] = -1
    edges = np.array([[1, 0], [0, 2], [3, 0]])
    fixed = [fixed_center, True, True, True]
    result = run(position.copy(), velocity.copy(), [2, 0, 0, 0], edges, 1, [3, 4, 2], [2, 1, 3],
                 [0, 0, -1], 0.25, fixed)
    np.testing.assert_array_equal(result.tension, [[5, 7, 2]])
    np.testing.assert_array_equal(result.node_force, [[[3, 7, -1], [-5, 0, -1], [0, -7, -1], [2, 0, -1]]])
    np.testing.assert_array_equal(result.reaction[0, 0], [-3, -7, 1] if fixed_center else [0, 0, 0])
    if not fixed_center:
        velocity[0, 0] = [0.375, 0.875, -0.125]
        position[0, 0] = velocity[0, 0] / 4
    np.testing.assert_array_equal(result.velocity, velocity)
    np.testing.assert_array_equal(result.position, position)


def test_unilateral(dtype):
    position = np.zeros((1, 6, 3), dtype=dtype)
    position[0, 1:, 0] = [0, 0.5, 1, 2, 2]
    velocity = np.zeros_like(position)
    velocity[0, 1:, 0] = [10, 10, 10, -4, -1]
    edges = np.array([[0, node] for node in range(1, 6)])
    with np.errstate(all='raise'):
        result = run(position, velocity, 1, edges, 1, 3, 1, 0, 0)
    np.testing.assert_array_equal(result.tension, [[0, 0, 0, 0, 2]])
    np.testing.assert_array_equal(result.node_force[0, :, 0], [2, 0, 0, 0, 0, -2])
    np.testing.assert_array_equal(result.position, position)
    np.testing.assert_array_equal(result.velocity, velocity)


def test_coincident_junctions_are_distinct(dtype):
    position = np.array([[[0, 0, 0], [0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [-3, 0, 0]]], dtype=dtype)
    edges = np.array([[0, 2], [1, 5], [3, 0], [0, 4]])
    result = run(position, np.zeros_like(position), 1, edges, 1, 1, 0, 0, 1)
    np.testing.assert_array_equal(result.velocity[0, :2], [[1, 1, 1], [-2, 0, 0]])


STAR = [(3, 0), (1, 3), (3, 4), (2, 3)]
LOOP = [(2, 0), (0, 3), (3, 2), (4, 3), (3, 1)]
CASES = [
    ('star', STAR, 7, 1),
    ('permuted', [STAR[index] for index in (2, 0, 3, 1)], 7, 1),
    ('loop', LOOP, 129, 1),
    ('toggle', STAR, 7, 3),
    ('trajectory', LOOP, 9, 4),
    ('parallel', [(0, 2), (0, 2), (2, 0), (4, 1)], 13, 1),
    ('limits', [(0, 1), (0, 2), (0, 3), (0, 4)], 3, 1),
    ('fixed', STAR, 1, 1),
    ('isolated', [], 6, 1),
]


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def backend(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv

    if request.param == 'compiler':
        compiler = fresh()
        batches = count()

        def compiled(kernel, *args):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                   simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)
    return request.param


def kernel_check(actual, expected, edges, external, fixed, dt, elastic, viscous, step, previous):
    scale = np.abs(external.astype(np.float64))
    for index, (start, end) in enumerate(edges):
        scale[:, start] += np.abs(expected.force_start[:, index])
        scale[:, end] += np.abs(expected.force_end[:, index])
    support = np.where(fixed[..., None], scale, 0.)
    sums = dict(tension=np.abs(elastic.astype(np.float64)) + np.abs(viscous.astype(np.float64)),
                node_force=scale, support_load=support, reaction=support)
    ratios = {}
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        bound = 16 * np.finfo(np.float32).eps * (1 + sums.get(name, np.abs(want.astype(np.float64))))
        if name in sums:
            bound *= step
        error = np.abs(got.astype(np.float64) - want)
        ratios[name] = float(np.max(error / bound, initial=0))
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(np.argmax(error / bound), error.shape))
        if name in ('position', 'velocity'):
            unchanged = fixed | (dt == 0)
            want = previous[name]
        elif name in ('tension', 'force_start', 'force_end'):
            unchanged = expected.tension == 0
        elif name in ('support_load', 'reaction'):
            unchanged = ~fixed
        else:
            continue
        np.testing.assert_array_equal(got[unchanged].view(np.uint32), want[unchanged].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('case,pairs,nenv,steps', CASES, ids=[case[0] for case in CASES])
def test_network(backend, case, pairs, nenv, steps):
    from neuron_sim.cable.core.cable_network import kernel as cable_network

    edges = np.array(pairs, np.int32).reshape(-1, 2)
    rng = np.random.default_rng(12323)
    nodes = (nenv, 5)
    branches = (nenv, len(edges))

    def uniform(low, high, shape):
        return rng.uniform(low, high, shape).astype(np.float32)

    position = uniform(-.1, .1, (*nodes, 3))
    position += np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [-1, .5, -.5]], np.float32)
    velocity = uniform(-.4, .4, position.shape)
    rest = uniform(.35, .75, branches)
    stiffness = uniform(.5, 4, branches)
    damping = uniform(.2, .9, branches)
    if case == 'permuted':
        order = [STAR.index(pair) for pair in pairs]
        rest, stiffness, damping = (array[:, order] for array in (rest, stiffness, damping))
    if case == 'limits':
        position[:] = [[0, 0, 0], [0, 0, 0], [0, .5, 0], [0, 0, 1], [2, 0, 0]]
        velocity[:] = [[0, 0, 0], [1, 0, 0], [0, 8, 0], [0, 0, 8], [-8, 0, 0]]
        rest.fill(1)
        stiffness.fill(2)
        damping.fill(1)
    want_position, want_velocity = position.copy(), velocity.copy()
    for step in range(1, steps + 1):
        fixed = rng.random(nodes) < .2
        fixed[:, 3] = case == 'fixed' or step % 2 == 0
        fixed[:, 0] = True
        mass = uniform(.4, 2, nodes)
        mass[fixed] = 0
        external = uniform(-1, 1, position.shape)
        dt = uniform(.001, .015, nodes)
        dt[::3, 2] = -0.
        enabled = np.ones(branches, bool)
        if case in ('toggle', 'trajectory', 'loop'):
            enabled = (np.indices(branches).sum(axis=0) + step) % 3 != 0
            enabled[0] = step % 2 == 0
        previous = dict(position=position.copy(), velocity=velocity.copy())
        actual = cable_network.run(position, velocity, mass, edges, rest, stiffness, damping, external, dt,
                                   fixed, enabled)
        expected = numpy_ref.run(want_position, want_velocity, mass, edges, rest, stiffness * enabled,
                                 damping * enabled, external, dt, fixed)
        start, end = edges.T
        delta = want_position[:, end] - want_position[:, start]
        length = np.hypot.reduce(delta, axis=-1)
        unit = np.divide(delta, length[..., None], out=np.zeros_like(delta), where=length[..., None] > 0)
        rate = np.sum((want_velocity[:, end] - want_velocity[:, start]) * unit, axis=-1)
        kernel_check(actual, expected, edges, external, fixed, dt, stiffness * enabled * (length - rest),
                     damping * enabled * rate, step, previous)
        position, velocity = actual.position, actual.velocity
        want_position, want_velocity = expected.position, expected.velocity
