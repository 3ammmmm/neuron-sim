"""Independent material interpolation, load replay and zipper history checks.

Compare both NKI execution levels with the reference and an independent edge lookup.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_zip_seam.reference import cloth_zip_seam
from neuron_sim.cloth.seams.cloth_zip_seam.reference import cloth_zip_seam as numpy_ref
from tests.support import compiled

LINES = ([3, 0, 5], [1, 7, 2, 6, 4])
LENGTHS = ([0, 1.25, 4], [0, 0.5, 2, 3, 5])
SAMPLES = [[0, 5], [0.4, 4.3], [1.25, 3], [1.9, 2.4], [3.7, 0.25], [4, 0]]
BOUNDS = [0, 0.125, 0.1875, 0.5, 0.75, 0.875, 1]
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _basis(dtype):
    basis = np.zeros((6, 2, 8))
    for side, nodes in enumerate(LINES):
        for index, node in enumerate(nodes):
            basis[:, side, node] = np.interp(np.array(SAMPLES, dtype=dtype)[:, side], LENGTHS[side],
                                            np.eye(len(nodes))[index])
    return basis


@pytest.mark.parametrize('count', [1, 7, 129])
def test_replay(dtype, count):
    rng = np.random.default_rng(2301)
    position, velocity = rng.uniform(-1, 1, (2, count, 8, 3)).astype(dtype)
    stiffness, damping = rng.uniform(0, 2, (2, count, 6)).astype(dtype)
    offset = rng.uniform(-0.5, 0.5, (count, 6, 3)).astype(dtype)
    fixed = rng.random((count, 8)) < 0.35
    progress = rng.uniform(0, 1, count).astype(dtype)
    reverse = np.arange(count) % 2 == 0
    previous = rng.random((count, 6)).astype(dtype)
    result = cloth_zip_seam(position, velocity, LINES, LENGTHS, SAMPLES, BOUNDS, progress, stiffness, damping,
                            reverse=reverse, fixed=fixed, rest_gap=offset, previous_closure=previous)
    basis = _basis(dtype)
    points, speeds = (np.einsum('csn,end->ecsd', basis, state) for state in (position, velocity))
    gap = points[:, :, 1] - points[:, :, 0] - offset
    relative = speeds[:, :, 1] - speeds[:, :, 0]
    closure = np.zeros((count, 6))
    front = np.empty(count)
    for env, amount in enumerate(progress.astype(float)):
        start, stop = (1 - amount, 1) if reverse[env] else (0, amount)
        front[env] = start if reverse[env] else stop
        for row, left in enumerate(BOUNDS[:-1]):
            right = BOUNDS[row + 1]
            closure[env, row] = max(0, min(stop, right) - max(start, left)) / (right - left)

    elastic = stiffness[..., None] * gap
    viscous = damping[..., None] * relative
    force = (elastic + viscous) * closure[..., None]
    pair = np.stack((force, -force), axis=2)
    energy = closure * (gap * elastic).sum(axis=-1) / 2
    loads = np.zeros(position.shape)
    scale = np.zeros_like(loads)
    for row in range(6):
        for side in range(2):
            contribution = basis[row, side, :, None] * pair[:, row, side, None, :]
            loads += contribution
            scale += abs(contribution)

    ratios = []

    def check(actual, expected, magnitude=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if magnitude is None else magnitude))
        ratio = np.max(abs(actual - expected) / bound)
        assert ratio <= 1
        ratios.append(ratio)

    check(result.front, front)
    check(result.closure, closure)
    check(result.change, closure - previous, closure + previous)
    check(result.point_position, points)
    check(result.point_velocity, speeds)
    check(result.gap, gap)
    check(result.relative_velocity, relative)
    check(result.point_force, pair, ((abs(elastic) + abs(viscous)) * closure[..., None])[:, :, None])
    check(result.energy, energy)
    check(result.node_force, loads, scale)
    check(result.reaction, np.where(fixed[..., None], -loads, 0), scale)
    equal(result.reaction[~fixed], 0)
    equal(result.point_force[closure == 0], 0)
    equal(result.energy[closure == 0], 0)
    equal(result.closure[closure == 1], 1)
    equal(result.closure[closure == 0], 0)


@pytest.mark.parametrize('reverse', [False, True])
def test_cross_segments_and_release(dtype, reverse):
    position = np.zeros((1, 8, 3), dtype=dtype)
    position[:, LINES[1], 1] = 2
    velocity = np.zeros_like(position)
    velocity[:, LINES[1], 2] = -3
    previous = np.zeros((1, 6), dtype=dtype)
    history = previous.copy()
    for front, prefix in [(0, [0]*6), (0.125, [1, 0, 0, 0, 0, 0]), (0.8125, [1, 1, 1, 1, 0.5, 0]),
                          (1, [1]*6), (0.34375, [1, 1, 0.5, 0, 0, 0]), (0.34375, [1, 1, 0.5, 0, 0, 0]),
                          (0, [0]*6)]:
        amount = 1 - front if reverse else front
        expected = np.array([prefix], dtype=dtype)
        if reverse:
            expected = 1 - expected
        result = cloth_zip_seam(position, velocity, LINES, LENGTHS, SAMPLES, BOUNDS, amount, 4, 2,
                                reverse=reverse, fixed=True, previous_closure=history)
        equal(history, previous)
        equal(result.front, [front])
        equal(result.closure, expected)
        equal(result.change, expected - previous)
        equal(result.point_force[:, :, 0], expected[..., None] * [0, 8, -6])
        equal(result.point_force[:, :, 1], -result.point_force[:, :, 0])
        equal(result.energy, expected * 8)
        equal(result.reaction, -result.node_force)
        if amount == 0:
            equal(result.node_force, 0)
            equal(result.reaction, 0)
        previous, history = expected, result.closure


@pytest.mark.parametrize('stiffness,damping', [(2, 0), (0, 4), (2, 4), (0, 0)])
def test_side_moments(dtype, stiffness, damping):
    position = np.array([[[1, 2, 3], [5, 6, -1], [1, 0, 0], [3, 4, 2], [7, 2, 4]]], dtype=dtype)
    velocity = np.zeros_like(position)
    velocity[0, 4] = [2, -4, 6]
    result = cloth_zip_seam(position, velocity, ([0, 1], [2, 3, 4]), ([0, 4], [0, 1, 3]),
                            [[1, 2]], [0, 1], 0.5, stiffness, damping, fixed=[True, False, False, True, False])
    points = np.array([[2, 3, 2], [5, 3, 3]])
    force = (stiffness * np.array([3, 0, 1]) + damping * np.array([1, -2, 3])) / 2
    loads = np.array([0.75, 0.25, 0, -0.5, -0.5])[:, None] * force
    equal(result.node_force[0], loads)
    equal(result.reaction[0], -loads * np.array([1, 0, 0, 1, 0])[:, None])
    moments = np.cross(position[0] - [1, -2, 3], result.node_force[0])
    equal(moments[:2].sum(axis=0), np.cross(points[0] - [1, -2, 3], force))
    equal(moments[2:].sum(axis=0), np.cross(points[1] - [1, -2, 3], -force))
    equal(moments.sum(axis=0), np.cross(points[0] - points[1], force))


def test_switch_direction_shared_node(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 4, 0]]], dtype=dtype)
    velocity = np.zeros_like(position)
    args = (position, velocity, ([0, 1], [1, 2]), ([0, 1], [0, 2]),
            [[0, 0], [0.5, 1], [1, 2]], [0, 0.25, 0.75, 1], 0.5, 2, 0)
    first = cloth_zip_seam(*args)
    second = cloth_zip_seam(*args, reverse=True, previous_closure=first.closure)
    equal(first.closure, [[1, 0.5, 0]])
    equal(second.change, [[-1, 0, 1]])
    equal(first.node_force[0], [[4.5, 1, 0], [-4, 0, 0], [-0.5, -1, 0]])
    equal(second.node_force[0], [[0.5, 1, 0], [0, 8, 0], [-0.5, -9, 0]])


def test_open_ignores_coefficients(dtype):
    state = np.ones((1, 8, 3), dtype=dtype)
    result = cloth_zip_seam(state, state, LINES, LENGTHS, SAMPLES, BOUNDS, 0, np.nan, np.inf, fixed=True)
    for field in (result.node_force, result.reaction, result.energy, result.point_force):
        equal(field, 0)


@pytest.mark.parametrize('field,value,error', [
    ('progress', -0.1, ValueError), ('progress', np.nan, ValueError), ('previous_closure', 1.1, ValueError),
    ('bounds', [0, 0.5, 0.5, 0.6, 0.7, 0.8, 1], ValueError), ('reverse', 1, TypeError),
    ('lengths', ([0, 2, 1], LENGTHS[1]), ValueError), ('samples', [[0, 5.1]] * 6, ValueError),
    ('lines', ([0, -1, 5], LINES[1]), IndexError), ('stiffness', -1, ValueError),
])
def test_invalid_inputs(field, value, error):
    state = np.zeros((1, 8, 3))
    args = dict(lines=LINES, lengths=LENGTHS, samples=SAMPLES, bounds=BOUNDS, progress=1, stiffness=2, damping=0)
    args[field] = value
    with pytest.raises(error):
        cloth_zip_seam(state, state, **args)


KERNEL_LINES = ((3, 0, 5), (1, 7, 2, 6, 4))
KERNEL_LENGTHS = (np.array([0, 1.25, 4], np.float32), np.array([0, .5, 2, 3, 5], np.float32))
KERNEL_SAMPLES = np.array([[0, 5], [.4, 4.3], [1.25, 3], [1.9, 2.4], [3.7, .25], [4, 0]], np.float32)
KERNEL_BOUNDS = np.array([0, .125, .1875, .5, .73, .875, 1], np.float32)
CASES = [
    pytest.param(1, 'open', [0.], id='open-poison'),
    pytest.param(1, 'full', [1.], id='full-knots'),
    pytest.param(7, 'advance', [.06, .32, .89], id='advance'),
    pytest.param(7, 'reverse', [1., .43, 0.], id='reverse-release'),
    pytest.param(7, 'switch', [.51, .51], id='switch-direction'),
    pytest.param(7, 'shared', [.75], id='shared-nodes'),
    pytest.param(7, 'remap', [.82, .26], id='moving-samples'),
    pytest.param(129, 'mixed', [None], id='mixed-tail'),
]


def _geometry(lines, lengths, samples):
    endpoints, weights = [], []
    for side, nodes in enumerate(lines):
        arc = lengths[side]
        coordinate = samples[:, side]
        start = np.count_nonzero(arc[None, 1:-1] < coordinate[:, None], axis=1)
        endpoints.append(np.asarray(nodes, np.int32)[start[:, None] + [0, 1]])
        fraction = (coordinate - arc[start]) / (arc[start + 1] - arc[start])
        weights.append(np.stack((1 - fraction, fraction), axis=-1))
    return np.stack(endpoints, axis=1), np.stack(weights, axis=1)


def _check(result, expected, edges, weights, fixed):
    equal = np.testing.assert_array_equal
    equal(result.edges, np.broadcast_to(edges, result.edges.shape), strict=True)
    ids = np.where(expected.closure > 0, np.arange(len(edges), dtype=np.int32), -1)
    equal(result.connection, ids, strict=True)
    equal(result.previous_closure, result.closure, strict=True)
    equal(result.closure[expected.closure == 0], 0.)
    equal(result.closure[expected.closure == 1], 1.)
    equal(result.point_force[ids < 0], 0.)
    equal(result.energy[ids < 0], 0.)
    equal(result.node_force[(ids < 0).all(axis=1)], 0.)
    equal(result.reaction[~fixed], 0.)
    equal(result.reaction[fixed], -result.node_force[fixed])
    equal(result.point_force[:, :, 0], -result.point_force[:, :, 1])
    fields = expected._asdict() | {'weights': np.broadcast_to(weights, result.weights.shape)}
    worst = 0.
    for name, reference in fields.items():
        actual = getattr(result, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        assert np.isfinite(actual).all(), name
        error = abs(actual.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (abs(reference.astype(np.float64)) + 1))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())


def _exercise(launch, nenv, mode, steps):
    from neuron_sim.cloth.seams.cloth_zip_seam import kernel

    rng = np.random.default_rng(123 + nenv)
    lines = (KERNEL_LINES[0], (1, 0, 2, 5, 4)) if mode == 'shared' else KERNEL_LINES
    position, velocity = rng.uniform(-1, 1, (2, nenv, 8, 3)).astype(np.float32)
    stiffness, damping = rng.uniform(.1, 2, (2, nenv, 6)).astype(np.float32)
    if mode == 'open':
        stiffness.fill(np.nan)
        damping.fill(np.inf)
    fixed = rng.random((nenv, 8)) < .4
    rest = rng.uniform(-.25, .25, (nenv, 6, 3)).astype(np.float32)
    previous = rng.random((nenv, 6), dtype=np.float32)
    reference_history = previous.copy()
    program = kernel.build(lines=lines, nodes=8, stitches=6)
    for step, amount in enumerate(steps):
        reverse = np.full(nenv, mode == 'reverse' or (mode == 'switch' and step == 1))
        if amount is None:
            progress = rng.random(nenv, dtype=np.float32)
            reverse[::2] = True
            progress[[0, -1]] = [1., 0.]
        else:
            progress = np.full(nenv, amount, np.float32)
        samples, lengths, bounds = KERNEL_SAMPLES, KERNEL_LENGTHS, KERNEL_BOUNDS
        if mode == 'remap' and step:
            samples = KERNEL_SAMPLES[::-1]
            lengths = (np.array([0, 2.5, 4], np.float32), KERNEL_LENGTHS[1])
            bounds = np.linspace(0, 1, 7, dtype=np.float32)
        args = (position, velocity, lines, lengths, samples, bounds, progress, stiffness, damping)
        flags = dict(reverse=reverse, fixed=fixed, rest_gap=rest)
        expected = numpy_ref(*args, previous_closure=reference_history, **flags)
        before = previous.copy()
        with patch.object(kernel, 'build', return_value=program):
            result = launch(*args, previous_closure=previous, **flags)
        np.testing.assert_array_equal(previous, before)
        _check(result, expected, *_geometry(lines, lengths, samples), fixed)
        previous, reference_history = result.previous_closure, expected.closure
        position += .125 * velocity
        velocity *= -.75


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,mode,steps', CASES)
def test_nki(nenv, mode, steps):
    from neuron_sim.cloth.seams.cloth_zip_seam import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def launch(*args, **kwargs):
        with simulator_only():
            return kernel.cloth_zip_seam(*args, **kwargs)

    _exercise(launch, nenv, mode, steps)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv,mode,steps', CASES)
def test_compiler(nenv, mode, steps, tmp_path):
    from neuron_sim.cloth.seams.cloth_zip_seam import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(*args, **kwargs):
        program, data = kernel.prepare(*args, **kwargs)
        outputs = []
        for batch in program.batches(data):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, output = compile_trn2(program.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            outputs.append(output)
        return kernel.unpack(data, outputs)

    _exercise(launch, nenv, mode, steps)
