"""Closed-form hinges and independent time and virtual-displacement differences.

Exercise the same physical cases through both NKI execution paths.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_axial_damping import reference as cable_axial_damping
from neuron_sim.cable.thermal.cable_bending_heat.reference import run
from neuron_sim.cable.thermal.cable_bending_heat.reference import run as reference
from tests.support import compiled

EDGES = np.array([[0, 1], [1, 2]])
CASES = ('bend', 'stretch', 'rotation', 'fixed', 'collapsed', 'collinear', 'shared', 'spatial', 'tail', 'isolated')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture
def corner(dtype):
    return np.array([[[0, 0, 0], [2, 0, 0], [2, 1, 0]]], dtype=dtype)


@pytest.mark.parametrize('sign', [-1, 1])
def test_reverse(corner, sign):
    velocity = np.zeros_like(corner)
    velocity[0, 2, 0] = -2 * sign
    result = run(corner, velocity, EDGES, 2, [2, 6], [10, 20, 30], 0.5)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]])
    np.testing.assert_array_equal(result.angle_rate, [[0, 2 * sign, 0]])
    np.testing.assert_array_equal(result.moment, [[0, -4 * sign, 0]])
    forces = sign * np.array([[[0, -2, 0], [-4, 2, 0], [4, 0, 0]]], dtype=corner.dtype)
    np.testing.assert_array_equal(result.node_force, forces, strict=True)
    np.testing.assert_array_equal(result.power, [[0, 8, 0]])
    np.testing.assert_array_equal(result.hinge_heat, [[0, 4, 0]])
    np.testing.assert_array_equal(result.node_capacity, [[1, 4, 3]])
    np.testing.assert_array_equal(result.node_heat, [[0.5, 2, 1.5]])
    np.testing.assert_array_equal(result.temperature, [[10.5, 20.5, 30.5]])
    np.testing.assert_array_equal(result.mechanical_work, [-4])
    np.testing.assert_array_equal(result.total_heat, [4])
    start, end = EDGES.T
    axial = cable_axial_damping.run(corner[:, start], corner[:, end], velocity[:, start], velocity[:, end], 2, True)
    np.testing.assert_array_equal(axial.extension_rate, 0)


@pytest.mark.parametrize('motion', ['rest', 'translation', 'rotation', 'stretch', 'fixed'])
def test_no_bending(corner, motion):
    velocity = np.zeros_like(corner)
    if motion == 'translation':
        velocity[:] = [7, -1, 4]
    elif motion == 'rotation':
        velocity[:] = np.cross(np.array([1, -3, 2], dtype=corner.dtype), corner) + [3, 1, -5]
    elif motion == 'stretch':
        velocity[:] = 3 * corner
        start, end = EDGES.T
        axial = cable_axial_damping.run(corner[:, start], corner[:, end], velocity[:, start], velocity[:, end], 2, True)
        np.testing.assert_array_equal(axial.extension_rate, [[6, 3]])
        axial_power = axial.force_start * velocity[:, start] + axial.force_end * velocity[:, end]
        np.testing.assert_array_equal(axial_power.sum(), -90)
    elif motion == 'fixed':
        velocity[0, 0, 1] = 1
    result = run(corner, velocity, EDGES, 2, 3, 42, 0.5, fixed=motion == 'fixed')
    for field in (*result[1:10], result.node_heat, result.mechanical_work, result.total_heat):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, 42)


def test_support_history(corner):
    velocity = np.full_like(corner, 7)
    velocity[0, 0] = [0, 2, 0]
    temperature = 20
    for step in (1, 2):
        result = run(corner, velocity, EDGES, 4, 2, temperature, 1, [False, True, True])
        np.testing.assert_array_equal(result.angle_rate, [[0, 1, 0]])
        np.testing.assert_array_equal(result.reaction, [[[0, 0, 0], [4, -2, 0], [-4, 0, 0]]])
        np.testing.assert_array_equal(result.mechanical_work, [-4])
        np.testing.assert_array_equal(result.temperature, 20 + step)
        temperature = result.temperature


@pytest.mark.parametrize('last', [[2, 0, 0], [3, 0, 0], [0, 0, 0]])
def test_undefined_axis(corner, last):
    corner[0, 2] = last
    velocity = np.zeros_like(corner)
    velocity[0, 1, 1] = 2
    with np.errstate(all='raise'):
        result = run(corner, velocity, EDGES, 3, 4, 12, 1)
    np.testing.assert_array_equal(result.hinge_valid, False)
    for field in (*result[1:10], result.node_heat):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, 12)


def test_disconnected(corner):
    position = np.concatenate([corner, corner, corner[:, :1]], axis=1)
    velocity = np.zeros_like(position)
    velocity[0, 2, 0] = -2
    edges = [[4, 5], [0, 1], [3, 4], [1, 2]]
    result = run(position, velocity, edges, 2, 2, 15, 0.5)
    np.testing.assert_array_equal(result.temperature, [[16, 16, 16, 15, 15, 15, 15]])
    np.testing.assert_array_equal(result.node_force[:, 3:], 0)
    np.testing.assert_array_equal(result.node_capacity, [[1, 2, 1, 1, 2, 1, 0]])


def test_collapsed_neighbor(corner):
    position = np.concatenate([corner[:, :1], corner], axis=1)
    velocity = np.zeros_like(position)
    velocity[0, 0, 1] = 12
    velocity[0, 3, 0] = -2
    with np.errstate(all='raise'):
        result = run(position, velocity, [[0, 1], [1, 2], [2, 3]], 2, [6, 2, 2], 10, 0.5)
    np.testing.assert_array_equal(result.hinge_valid, [[False, False, True, False]])
    np.testing.assert_array_equal(result.node_force, [[[0, 0, 0], [0, -2, 0], [-4, 2, 0], [4, 0, 0]]])
    np.testing.assert_array_equal(result.node_heat, [[0, 1, 2, 1]])
    np.testing.assert_array_equal(result.temperature, [[10, 10.25, 11, 11]])


@pytest.mark.parametrize('damping,capacity,dt', [(-1, 1, 1), (1, 0, 1), (1, np.inf, 1), (1, 1, -1)])
def test_invalid_material(corner, damping, capacity, dt):
    with pytest.raises(ValueError, match='finite|positive'):
        run(corner, corner, EDGES, damping, capacity, 20, dt)


@pytest.mark.parametrize('damping,dt', [(0, 1), (1, 0)])
def test_zero_heat(corner, damping, dt):
    velocity = np.zeros_like(corner)
    velocity[0, 2, 0] = 1
    result = run(corner, velocity, EDGES, damping, 2, 10, dt)
    np.testing.assert_array_equal(result.angle_rate, [[0, -1, 0]])
    np.testing.assert_array_equal(result.power, [[0, damping, 0]])
    np.testing.assert_array_equal(result.node_heat, 0)
    np.testing.assert_array_equal(result.temperature, 10)


def angle_difference(points, direction):
    step = np.longdouble(1) / 256

    def angle(offset):
        segments = np.diff(points + offset * step * direction, axis=1)
        lengths = np.linalg.norm(segments, axis=2)
        dots = np.sum(segments[:, :-1] * segments[:, 1:], axis=2)
        return np.arccos(dots / (lengths[:, :-1] * lengths[:, 1:]))

    weights = (672, -168, 32, -3)
    return sum(weight * (angle(dist) - angle(-dist)) for dist, weight in enumerate(weights, 1)) / (840 * step)


def reference_check(name, actual, expected, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = abs(expected)
    ratio = abs(actual.astype(np.longdouble) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert ratio.max() <= 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_spatial_chain(dtype, nenv):
    rng = np.random.default_rng(4040)
    path = np.array([3, 0, 4, 2, 1])
    order = [2, 0, 3, 1]
    edges = np.column_stack((path[:-1], path[1:]))[order]
    position = np.empty((nenv, 5, 3), dtype=dtype)
    base = [[0, 0, 0], [2, 0, 0], [2, 1.5, 0], [2, 2, 2], [0, 3, 2]]
    position[:, path] = base + rng.uniform(-0.125, 0.125, position.shape)
    velocity = rng.uniform(-0.5, 0.5, position.shape).astype(dtype)
    fixed = rng.random((nenv, 5)) < 0.2
    damping = rng.uniform(0.5, 1.5, fixed.shape).astype(dtype)
    capacity = rng.uniform(1, 5, (nenv, 4)).astype(dtype)
    temperature = rng.uniform(10, 30, fixed.shape).astype(dtype)
    dt = rng.uniform(0.125, 0.5, (nenv, 1)).astype(dtype)
    result = run(position, velocity, edges, damping, capacity[:, order], temperature, dt, fixed)
    points = position[:, path].astype(np.longdouble)
    speed = np.where(fixed[..., None], 0, velocity).astype(np.longdouble)
    middle = path[1:-1]
    rate = angle_difference(points, speed[:, path])
    moment = -damping[:, middle] * rate
    power = -moment * rate
    heat = power * dt
    valid = np.zeros_like(fixed)
    valid[:, middle] = True
    np.testing.assert_array_equal(result.hinge_valid, valid)
    for name, values in [('angle_rate', rate), ('moment', moment), ('power', power), ('hinge_heat', heat)]:
        field = getattr(result, name)
        np.testing.assert_array_equal(field[~valid], 0)
        reference_check(name, field[:, middle], values, dtype)

    force = np.zeros_like(points)
    scale = np.zeros_like(force)
    virtual = rng.uniform(-0.5, 0.5, points.shape).astype(dtype)
    virtual_work = (moment * angle_difference(points, virtual[:, path].astype(np.longdouble))).sum(axis=1)
    local = np.zeros((3, *force.shape), dtype=np.longdouble)
    for index, node in enumerate(path):
        for axis in range(3):
            displacement = np.zeros_like(points)
            displacement[:, index, axis] = 1
            components = moment * angle_difference(points, displacement)
            force[:, node, axis] = components.sum(axis=1)
            scale[:, node, axis] = abs(components).sum(axis=1)
            for hinge in range(max(0, index - 2), min(index + 1, 3)):
                local[index - hinge, :, middle[hinge], axis] = components[:, hinge]
    for offset, field in enumerate(('force_start', 'force_middle', 'force_end')):
        reference_check(field, getattr(result, field), local[offset], dtype)
    reference_check('node_force', result.node_force, force, dtype, scale)
    reference_check('reaction', result.reaction, np.where(fixed[..., None], -force, 0), dtype, scale)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    reference_check('virtual_work', (result.node_force * virtual).sum(axis=(1, 2)), virtual_work, dtype,
                    abs(force * virtual).sum(axis=(1, 2)))

    node_capacity = np.zeros(fixed.shape, dtype=np.longdouble)
    energy = np.zeros_like(node_capacity)
    for edge, edge_capacity in enumerate(capacity.astype(np.longdouble).T):
        node_capacity[:, path[edge:edge + 2]] += edge_capacity[:, None] / 2
    for hinge, amount in enumerate(heat.T):
        pair = capacity[:, hinge:hinge + 2].astype(np.longdouble)
        weights = np.column_stack((pair[:, 0], pair.sum(axis=1), pair[:, 1]))
        energy[:, path[hinge:hinge + 3]] += amount[:, None] * weights / weights.sum(axis=1, keepdims=True)
    reference_check('node_capacity', result.node_capacity, node_capacity, dtype)
    reference_check('node_heat', result.node_heat, energy, dtype)
    reference_check('temperature', result.temperature, temperature + energy / node_capacity, dtype)
    reference_check('total_heat', result.total_heat, heat.sum(axis=1), dtype)
    work_scale = abs(force * speed).sum(axis=(1, 2)) * dt[:, 0]
    reference_check('mechanical_work', result.mechanical_work, -heat.sum(axis=1), dtype, work_scale)


def frame(case, size=None):
    count = size or {'bend': 1, 'tail': 129}.get(case, 7)
    points = [[0, 0, 0], [2, 0, 0], [2, 1, 0]]
    edges = [[0, 1], [1, 2]]
    if case in ('collapsed', 'shared', 'tail', 'spatial'):
        points.extend([[2, 1, 2], [9, 8, 7]])
        edges = [[2, 3], [0, 1], [1, 2]]
    if case == 'isolated':
        edges = [[2, 0]]
    edges = np.array(edges, np.int32)
    position = np.tile(np.array(points, np.float32), (count, 1, 1))
    velocity = np.zeros_like(position)
    velocity[:, 2, 0] = -2
    fixed = np.zeros(position.shape[:2], bool)
    damping = np.full(fixed.shape, 2, np.float32)
    capacity = np.tile(np.array([2, 6, 4][:len(edges)], np.float32), (count, 1))
    temperature = np.tile(np.arange(1, len(points) + 1, dtype=np.float32) * 10, (count, 1))
    dt = np.full((count, 1), 0.5, np.float32)
    if case == 'stretch':
        velocity[:] = 3 * position
    elif case == 'rotation':
        velocity[:] = np.cross(np.array([1, -2, 3], np.float32), position) + [2, 0, 1]
    elif case == 'fixed':
        velocity[:, 0, 1] = 3
        fixed[::2, 0] = True
        fixed[1::2, 2] = True
        fixed[-1] = True
    elif case == 'collinear':
        position[::2, 2] = [4, 0, 0]
        position[1::2, 2] = [0, 0, 0]
    elif case == 'collapsed':
        position[::2, 0] = position[::2, 1]
        position[1::2, 1] = position[1::2, 2]
        velocity[:, 3, 1] = 2
    elif case == 'shared':
        velocity[:, 3, 1] = 3
        velocity[:, 1, 2] = -1
        damping[0, 1] = 0
        dt[1] = 0
    elif case in ('spatial', 'tail'):
        rng = np.random.default_rng(140)
        position += rng.uniform(-0.25, 0.25, position.shape).astype(np.float32)
        velocity[:] = rng.uniform(-0.5, 0.5, position.shape)
        fixed[:] = rng.random(fixed.shape) < 0.2
        damping[:] = rng.uniform(0.1, 1.5, damping.shape)
        capacity[:] = rng.uniform(0.5, 6, capacity.shape)
        dt[:] = rng.uniform(0.01, 0.5, dt.shape)
        if case == 'tail':
            position[::5, 1] = position[::5, 0]
            fixed[-1] = False
    return position, velocity, edges, damping, capacity, temperature, dt, fixed


def kernel_check(case, actual, expected):
    assert actual._fields == expected._fields
    worst = (0., '', 0)
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype, name
        if target.dtype == np.bool_:
            np.testing.assert_array_equal(result, target)
            continue
        assert np.isfinite(result).all(), name
        error = np.abs(result.astype(np.float64) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(np.float64))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        assert ratio[index] <= 1, (name, index, result[index], target[index], ratio[index])
        np.testing.assert_array_equal(result[target == 0], 0, err_msg=name)
    cold = expected.node_heat == 0
    np.testing.assert_array_equal(actual.temperature[cold], expected.temperature[cold])
    if case == 'bend':
        np.testing.assert_array_equal(expected.node_force[0], [[0, -2, 0], [-4, 2, 0], [4, 0, 0]])
        np.testing.assert_array_equal(expected.node_heat[0], [0.5, 2, 1.5])
        np.testing.assert_array_equal(expected.mechanical_work, [-4])
    if case == 'shared':
        assert (actual.power[-1, 1:3] > 0).all()


@pytest.mark.simulator
def test_nki_broadcast_support():
    from neuron_sim.cable.thermal.cable_bending_heat import kernel as cable

    position, velocity, edges, *_ = frame('bend')
    velocity[0, 0, 1] = 2
    args = position, velocity, edges, 4, [2, 2], 20, 1, [False, True, True]
    actual = cable.run(*args)
    kernel_check('support', actual, reference(*args))
    np.testing.assert_array_equal(actual.reaction[:, 1:], -actual.node_force[:, 1:])
    np.testing.assert_array_equal(actual.temperature, 21)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    import nki

    from neuron_sim.cable.thermal.cable_bending_heat import kernel as cable

    args = frame(case)
    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        actual = cable.run(*args)
    assert simulate.call_count == (len(args[0]) + 127) // 128
    kernel_check(case, actual, reference(*args))


@pytest.fixture(scope='module')
def compiler():
    return compiled.fresh()


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, compiler, tmp_path):
    from neuron_sim.cable.thermal.cable_bending_heat import kernel as cable

    args = frame(case)
    expected = reference(*args)
    count, nodes = args[0].shape[:2]
    kernel = cable.build(nodes, args[2])
    assert kernel.writes == expected._fields
    data = SimpleNamespace(nenv=count, **dict(zip(kernel.reads, (*args[:2], *args[3:]), strict=True)))
    batches = []
    for batch, inputs in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0 and sum(compiler.instruction_counts(folder).values()) > 0
        fields = []
        for output, target in zip(outputs, expected, strict=True):
            rows = target.shape[1] if target.ndim > 1 else 1
            assert output.shape == (128, 1, rows, 3 if target.ndim == 3 else 1)
            if target.dtype == np.bool_:
                assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
            else:
                assert output.dtype == np.float32
            fields.append(output.reshape(128, *target.shape[1:]).astype(target.dtype, copy=False))
        batches.append(fields)
    assert len(batches) == (count + 127) // 128
    actual = cable.CableBendingHeat(*(np.concatenate(parts)[:count] for parts in zip(*batches, strict=True)))
    kernel_check(case, actual, expected)
