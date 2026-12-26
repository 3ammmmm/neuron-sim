"""Per-stitch mechanics, virtual work and assembly checks for cloth seams, then the kernel against the reference.

The simulator cases cover NKI stitch interpolation, constitutive law and repeated endpoint assembly.
The compiled cases run the lowered trn2 program, including dynamic stitch edits and tail batches.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_seam.reference import cloth_seam
from neuron_sim.cloth.seams.cloth_seam.reference import cloth_seam as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

EDGES = np.array([[[0, 1], [2, 3]], [[0, 1], [3, 4]], [[1, 5], [4, 5]]])
COORD = np.array([[0.125, 0.25], [0.75, 0.5], [0.25, 0.75]])
NODES = [[[0, 0, 0], [4, 0, 0], [0, 2, 0], [2, 2, 0], [4, 2, 1], [5, 1, 1]]]
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('height, rest, speed', [(0, 0, 0), (2, 0, 0), (2, 2, 0), (2, 1, 3), (0, 0, -2)])
def test_pull(dtype, height, rest, speed):
    position = np.array(NODES, dtype=dtype)
    position[:, 2:4, 1] = height
    velocity = np.full_like(position, [3, -1, 4])
    velocity[:, 2:4, 1] += speed
    result = cloth_seam(position, velocity, EDGES[:1], COORD[:1], 4, 3, [0, rest, 0], True)
    tension = 4 * (height - rest) + 3 * speed
    expected = np.zeros_like(position)
    expected[0, :, 1] = tension * np.array([0.875, 0.125, -0.75, -0.25, 0, 0])
    equal(result.point_position[0, 0], [[0.5, 0, 0], [0.5, height, 0]])
    equal(result.point_velocity[0, 0], [[3, -1, 4], [3, speed - 1, 4]])
    equal(result.node_force, expected)
    equal(result.reaction, -expected)
    equal(result.energy, [[2 * (height - rest)**2]])


def _reference(position, velocity, coords, stiffness, damping, offset, fixed, active):
    points = np.empty((len(position), len(EDGES), 2, 3))
    speeds = np.empty_like(points)
    forces = np.zeros_like(points)
    gaps = np.empty_like(offset, dtype=float)
    relative = np.empty_like(gaps)
    energy = np.zeros(active.shape)
    loads = np.zeros(position.shape)
    scale = np.zeros_like(loads)
    for env in range(len(position)):
        for seam, sides in enumerate(EDGES):
            key = env, seam
            for side, (start, end) in enumerate(sides):
                fraction = float(coords[seam, side])
                for state, out in ((position, points), (velocity, speeds)):
                    first, last = state[env, [start, end]].astype(float)
                    out[env, seam, side] = first + fraction * (last - first)
            gaps[key] = points[key][1] - (points[key][0] + offset[key])
            relative[key] = speeds[key][1] - speeds[key][0]
            if not active[key]:
                continue
            energy[key] = float(stiffness[key]) / 2 * (gaps[key] @ gaps[key])
            for side, (start, end) in enumerate(sides):
                force = (-1)**side * (stiffness[key] * gaps[key] + damping[key] * relative[key])
                forces[env, seam, side] = force
                tail = coords[seam, side] * force
                for node, part in ((start, force - tail), (end, tail)):
                    loads[env, node] += part
                    scale[env, node] += abs(part)
    return (points, speeds, gaps, relative, forces, loads, -loads * fixed[..., None], energy), scale


def _check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = (abs(actual.astype(float) - expected) / bound).max()
    assert ratio <= 1, ratio
    return ratio


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    rng = np.random.default_rng(610)

    def sample(*shape):
        return rng.random(shape).astype(dtype)

    position = sample(count, 6, 3)
    velocity = sample(count, 6, 3) - 0.5
    coords = sample(3, 2)
    coords[2] = [1, 0]
    stiffness, damping = sample(2, count, 3)
    offset = sample(count, 3, 3) - 0.5
    fixed = sample(count, 6) < 0.5
    active = sample(count, 3) > 0.3
    active[0] = True
    args = coords, stiffness, damping, offset, fixed, active
    expected, scale = _reference(position, velocity, *args)
    result = cloth_seam(position, velocity, EDGES, *args)
    ratios = []
    for field, value, target in zip(result._fields, result, expected, strict=True):
        assert value.dtype == dtype
        ratios.append(_check(value, target, scale if field in ('node_force', 'reaction') else None))
    equal(result.reaction[~fixed], 0)
    equal(result.reaction[fixed], -result.node_force[fixed])
    equal(result.point_force[~active], 0)
    equal(result.energy[~active], 0)
    equal(result.point_force.sum(axis=2), 0)
    ratios.append(_check(result.node_force.sum(axis=1), np.zeros((count, 3)), scale.sum(axis=1)))


@pytest.mark.parametrize('swap_sides', [False, True])
def test_reverse(dtype, swap_sides):
    position = np.array(NODES, dtype=dtype)
    velocity = position[..., ::-1]
    offset = np.array([0.5, -1, 0.25], dtype=dtype)
    original = cloth_seam(position, velocity, EDGES, COORD, 2, 1, offset)
    if swap_sides:
        reverse = cloth_seam(position, velocity, EDGES[:, ::-1], COORD[:, ::-1], 2, 1, -offset)
        equal(reverse.gap, -original.gap)
        equal(reverse.point_force, original.point_force[:, :, ::-1])
    else:
        reverse = cloth_seam(position, velocity, EDGES[..., ::-1], 1 - COORD, 2, 1, offset)
        equal(reverse.point_position, original.point_position)
        equal(reverse.point_velocity, original.point_velocity)
    equal(reverse.node_force, original.node_force)
    equal(reverse.energy, original.energy)


def test_damping_power(dtype):
    position = np.array(NODES, dtype=dtype)
    velocity = position[..., [1, 2, 0]]
    result = cloth_seam(position, velocity, EDGES, COORD, 0, 3)
    power = (result.node_force * velocity).sum()
    assert power == -3 * (result.relative_velocity**2).sum() < 0
    equal(result.energy, 0)


@pytest.mark.parametrize('active', [True, [False, True, True]])
def test_energy_gradient(dtype, active):
    position = np.array(NODES, dtype=dtype)

    def evaluate(state):
        return cloth_seam(state, np.zeros_like(state), EDGES, COORD, [1, 2, 3], 0, [0.25, 1, -0.5], active=active)

    step = dtype(1 / 64)
    gradient = np.empty_like(position)
    for index in np.ndindex(position.shape):
        delta = np.zeros_like(position)
        delta[index] = step
        plus = evaluate(position + delta).energy.sum()
        minus = evaluate(position - delta).energy.sum()
        gradient[index] = (plus - minus) / (2 * step)
    equal(evaluate(position).node_force, -gradient)


def test_disabled(dtype):
    position = np.array(NODES, dtype=dtype)
    result = cloth_seam(position, position, EDGES, COORD, np.nan, np.nan, fixed=True, active=False)
    equal(result.gap[0, 0], [0, 2, 0])
    equal(result.relative_velocity, result.gap)
    for field in result[4:]:
        equal(field, 0)


def test_reference_empty(dtype):
    position = np.array(NODES, dtype=dtype)
    result = cloth_seam(position, position, EDGES[:0], COORD[:0], 1, 1)
    assert result.point_force.shape == (1, 0, 2, 3)
    equal(result.node_force, np.zeros_like(position))
    equal(result.reaction, np.zeros_like(position))


def sample(count, case='shared'):
    rng = np.random.default_rng(110)
    position, velocity = rng.standard_normal((2, count, 6, 3), dtype=np.float32)
    stiffness, damping = rng.random((2, count, 3), dtype=np.float32)
    rest = rng.random((count, 3, 3), dtype=np.float32) - 0.5
    active = rng.random((count, 3)) > 0.3
    active[-1] = True
    fixed = rng.random((count, 6)) < 0.5
    fixed[-1, :2] = [True, False]
    edges = EDGES
    coordinate = rng.random((3, 2), dtype=np.float32)
    if case == 'reverse':
        edges, coordinate = edges[..., ::-1], 1 - coordinate
    elif case == 'swap':
        edges, coordinate, rest = edges[:, ::-1], coordinate[:, ::-1], -rest
    elif case == 'reroute':
        edges = np.array([[[5, 1], [3, 0]], [[2, 0], [5, 4]], [[0, 3], [0, 2]]])
    elif case == 'ends':
        coordinate = np.array([[1, 0], [0, 1], [1, 1]], np.float32)
    elif case == 'coincident':
        edges = np.zeros_like(edges)
    elif case == 'released':
        active[:] = False
    elif case == 'partial':
        active[:, 1] = False
    elif case == 'damping':
        stiffness[:] = 0
    elif case == 'elastic':
        damping[:] = 0
    elif case == 'fixed':
        fixed[:] = True
    else:
        assert case == 'shared'
    stiffness[~active] = damping[~active] = np.nan
    return position, velocity, edges, coordinate, stiffness, damping, rest, fixed, active


def check(result, args):
    expected = numpy_ref(*args)
    assert result._fields == expected._fields
    position, _, edges, coordinate, _, _, _, fixed, active = args
    scale = np.zeros_like(position, dtype=float)
    for (seam, side, endpoint), node in np.ndenumerate(edges):
        fraction = coordinate[seam, side]
        weight = fraction if endpoint else 1 - fraction
        scale[:, node] += abs(weight * expected.point_force[:, seam, side])
    ratios = {}
    for field, actual, target in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        assert np.isfinite(actual).all(), field
        bound_scale = scale if field in ('node_force', 'reaction') else None
        ratios[field] = _check(actual, target, bound_scale)
    equal(result.point_force[:, :, 0], -result.point_force[:, :, 1])
    equal(result.point_force[~active].view(np.uint32), expected.point_force[~active].view(np.uint32))
    equal(result.energy[~active].view(np.uint32), 0)
    equal(result.reaction[~fixed].view(np.uint32), 0)
    equal(result.reaction[fixed].view(np.uint32), (-result.node_force[fixed]).view(np.uint32))
    released = ~active.any(axis=1)
    equal(result.node_force[released].view(np.uint32), 0)
    _check(result.node_force.sum(axis=1), np.zeros((len(position), 3)), scale.sum(axis=1))


def kernel_run(args, group=1):
    from neuron_sim.cloth.seams.cloth_seam import kernel
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        result = kernel.cloth_seam(*args, G=group)
    check(result, args)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 1), (129, 2)])
@pytest.mark.parametrize('case', ['shared', 'reroute', 'partial', 'ends'])
def test_stitches(count, group, case):
    kernel_run(sample(count, case), group)


@pytest.mark.simulator
def test_kernel_same_build(monkeypatch):
    from neuron_sim.cloth.seams.cloth_seam import kernel

    program = kernel.build(nodes=6, seams=3)
    monkeypatch.setattr(kernel, 'build', lambda **kwargs: program)
    for case in ('shared', 'ends', 'reroute', 'released'):
        kernel_run(sample(7, case))


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['ownership', 'missing'])
def test_reject_bad_assembly(monkeypatch, fault):
    from neuron_sim.cloth.seams.cloth_seam import kernel
    from tests.support.kernel_contract_checks import simulator_only

    assemble = kernel._assemble

    def broken(cx, pair, weights, masks):
        if fault == 'ownership':
            masks[0], masks[1] = masks[1], masks[0]
        else:
            cx.issue('fill', weights.rows(0, 1), weights.rows(0, 1), 0.)
        return assemble(cx, pair, weights, masks)

    monkeypatch.setattr(kernel, '_assemble', broken)
    args = sample(7)
    with simulator_only():
        result = kernel.cloth_seam(*args)
    with pytest.raises(AssertionError):
        check(result, args)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['reverse', 'swap'])
def test_orientation(case):
    original = kernel_run(sample(7))
    changed = kernel_run(sample(7, case))
    equal(changed.energy, original.energy)
    _check(changed.node_force, original.node_force)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['released', 'fixed', 'coincident', 'elastic', 'damping'])
def test_limits(case):
    args = sample(7, case)
    result = kernel_run(args)
    if case == 'damping':
        equal(result.energy, 0)
        assert (result.node_force * args[1]).sum() < 0
    if case == 'released':
        assert result.gap.any() and result.relative_velocity.any()


@pytest.mark.simulator
def test_unequal_edges():
    from neuron_sim.cloth.seams.cloth_seam import kernel
    from tests.support.kernel_contract_checks import simulator_only

    position = np.array(NODES, np.float32)
    velocity = np.zeros_like(position)
    velocity[:, 2:4, 1] = 2
    with simulator_only():
        result = kernel.cloth_seam(position, velocity, EDGES[:1], COORD[:1], 4, 3, [0, 1, 0], True)
    equal(result.point_position[0, 0], [[0.5, 0, 0], [0.5, 2, 0]])
    equal(result.node_force[0, :, 1], [8.75, 1.25, -7.5, -2.5, 0, 0])
    equal(result.reaction, -result.node_force)
    equal(result.energy, [[2]])


@pytest.mark.simulator
def test_kernel_empty():
    from neuron_sim.cloth.seams.cloth_seam import kernel

    position = np.array(NODES, np.float32)
    result = kernel.cloth_seam(position, position, EDGES[:0], COORD[:0], 1, 1)
    equal(result.node_force, np.zeros_like(position))
    assert result.point_force.shape == (1, 0, 2, 3)


@pytest.mark.simulator
@pytest.mark.parametrize('index,value,error', [(2, EDGES + 1, IndexError), (3, -0.25, ValueError),
                                               (4, np.nan, ValueError), (7, 1, TypeError)])
def test_invalid(index, value, error):
    from neuron_sim.cloth.seams.cloth_seam import kernel

    args = list(sample(1))
    args[index] = value
    with pytest.raises(error):
        kernel.cloth_seam(*args)


@pytest.fixture
def run(tmp_path):
    from nki import _config

    from neuron_sim.cloth.seams.cloth_seam import kernel
    from neuron_sim.runtime.conv import CAPACITY

    compile_trn2 = compiled.namespace()['compile_trn2']
    launches = count()

    def simulate(program, args):
        data = kernel.prepare(*args)
        width = 128 * program.G
        chunks = []
        for start, batch in zip(range(0, data.nenv, width), program.batches(data), strict=True):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(program.function, *batch, artifacts_dir=str(folder),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
            assert 0 < program.sbuf_peak <= CAPACITY
            assert report['instructions']['DMA'] == program.instructions['DMA'] == 17
            nodes, seams = data.position.shape[1], data.active.shape[1]
            points, vectors, loads = (seams, 2, 3), (seams, 3), (nodes, 3)
            shapes = points, points, vectors, vectors, points, loads, loads, (seams,)
            chunk = []
            for raw, shape in zip(outputs, shapes, strict=True):
                assert raw.dtype == np.float32 and raw.shape[:2] == (128, program.G)
                chunk.append(raw.reshape(width, *shape)[:data.nenv - start])
            chunks.append(chunk)
        result = kernel.ClothSeam(*(np.concatenate(parts) for parts in zip(*chunks, strict=True)))
        check(result, args)
        return result

    return simulate


@pytest.mark.compiled
@pytest.mark.parametrize('nenv,case', [(1, 'shared'), (7, 'shared'), (129, 'shared'), (129, 'partial'),
                                       (7, 'reverse'), (7, 'swap'), (7, 'ends'), (7, 'coincident'),
                                       (7, 'elastic'), (7, 'damping'), (7, 'fixed'), (7, 'released'),
                                       (1, 'reroute'), (129, 'reroute')])
def test_compiled(run, nenv, case):
    from neuron_sim.cloth.seams.cloth_seam import kernel

    run(kernel.build(nodes=6, seams=3), sample(nenv, case))


@pytest.mark.compiled
def test_grouped(run):
    from neuron_sim.cloth.seams.cloth_seam import kernel

    run(kernel.build(nodes=6, seams=3, G=2), sample(129, 'ends'))


@pytest.mark.compiled
def test_compiled_same_build(run):
    from neuron_sim.cloth.seams.cloth_seam import kernel

    program = kernel.build(nodes=6, seams=3)
    original = run(program, sample(7))
    moved = run(program, sample(7, 'ends'))
    rerouted = run(program, sample(7, 'reroute'))
    released = run(program, sample(7, 'released'))
    assert not np.array_equal(original.point_position, moved.point_position)
    assert not np.array_equal(original.node_force, rerouted.node_force)
    np.testing.assert_array_equal(original.gap, released.gap)
    np.testing.assert_array_equal(released.node_force, 0)
