"""Separating-axis queries: the reference on closed forms and MuJoCo C contacts, then the kernel against it.

The middle part checks the float32 normalization of candidate axes against scalar arithmetic.
"""

import math
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.contact.convex_ccd.convex_sat import reference as numpy_ref
from neuron_sim.contact.convex_ccd.convex_sat.reference import _unit, _winner, sat_box_box, sat_gaussmap
from neuron_sim.contact.core.mesh import _hull, make_convex
from neuron_sim.runtime import loader
from neuron_sim.runtime.loader import put_model
from tests.support import compiled
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, field, dtype):
    testing.assert_fields({field: actual}, {field: np.asarray(expected, dtype=dtype)},
                          'narrowphase_capsule_capsule', dtype=dtype)


def rotation(direction, angle, dtype):
    direction = direction / np.linalg.norm(direction)
    skew = np.cross(np.eye(3), direction)
    return (np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew).astype(dtype)


def box(dtype):
    dirs = np.eye(3, dtype=dtype)
    return np.array(list(product((-1, 1), repeat=3)), dtype=dtype), np.concatenate((dirs, -dirs)), dirs


def test_ordered_tie_band(dtype):
    eps = np.finfo(dtype).eps
    for scale in (dtype(.0001), dtype(1), dtype(10000)):
        for sign in (1, -1):
            costs = scale * (dtype(sign) - np.array([0, 12, 24, 30], dtype=dtype) * eps)
            assert _winner(costs[:2]) == 0
            assert _winner(costs) == 2
    assert _winner(np.array([np.inf, np.inf], dtype=dtype)) == 0
    assert _winner(np.array([np.inf, 0, -1], dtype=dtype)) == 2


def test_box_faces(dtype):
    verts, normals, dirs = box(dtype)
    shifts = np.arange(-6, 6, dtype=dtype).reshape(3, 4) / 4
    verts_b = verts + shifts[..., None, None] * dirs[0]
    axis, sign, edge = sat_box_box(verts, verts_b, normals, normals, dirs, dirs)
    check(axis, np.broadcast_to(dirs[0], (3, 4, 3)), 'contact_frame', dtype)
    np.testing.assert_array_equal(sign, np.where(shifts < 0, -1, 1))
    np.testing.assert_array_equal(edge, np.zeros((3, 4), bool))
    oriented = axis * sign[..., None].astype(dtype)
    depth = (verts * oriented[..., None, :]).sum(-1).max(-1) - (verts_b * oriented[..., None, :]).sum(-1).min(-1)
    check(depth, 2 - abs(shifts), 'contact_dist', dtype)


@pytest.mark.parametrize(('rot_axis', 'expect_edge'), [([1, 1, 1], True), ([0, 1, .08], False)])
def test_box_45_degree_edges(dtype, rot_axis, expect_edge):
    verts, normals, dirs = box(dtype)
    rot = rotation(rot_axis, np.pi / 4, dtype)
    direction = np.cross(dirs[0], rot[0])
    direction /= np.linalg.norm(direction)
    mid_a = np.sign(direction) * [0, 1, 1]
    mid_b = (np.sign(-rot @ direction) * [0, 1, 1]) @ rot
    shift = (mid_a - mid_b - 0.03 * direction).astype(dtype)
    axis, sign, edge = sat_box_box(verts, verts @ rot + shift, normals, normals @ rot, dirs, rot)
    assert edge == expect_edge
    check(axis * dtype(sign), direction, 'contact_frame', dtype)


def pose(hull, rot, shift):
    verts = hull.vert @ rot + shift
    return (verts[hull.face], verts, hull.face_normal @ rot, verts[hull.edge], hull.edge_face_normal @ rot)


def query(first, second, **masks):
    return sat_gaussmap(first[1].mean(axis=-2), *[item for pair in zip(first, second, strict=True) for item in pair],
                        **masks)


def tetra(dtype):
    verts = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], dtype=dtype)
    return _hull(verts, [[0, 3, 2], [1, 2, 3], [0, 2, 1], [0, 1, 3]])


@pytest.mark.parametrize('gap', [-0.125, 0.25])
def test_tetra_faces(dtype, gap):
    hull = tetra(dtype)
    first = pose(hull, np.eye(3, dtype=dtype), 0)
    normal = first[2][0]
    height = (hull.vert @ normal).max()
    second = pose(hull, -np.eye(3, dtype=dtype), (2 * height + gap) * normal)
    axis, depth, _, _, _, separated = query(first, second)
    assert separated == (gap > 0)
    if gap <= 0:
        check(axis, normal, 'contact_frame', dtype)
        check(depth, -gap, 'contact_dist', dtype)


def test_tetra_edges(dtype):
    hull = tetra(dtype)
    first = pose(hull, np.eye(3, dtype=dtype), 0)
    second = pose(hull, np.eye(3, dtype=dtype), np.array([0, 0, 1.875], dtype=dtype))
    _, depth, pair, dist, axis, separated = query(first, second)
    assert not separated and depth > -dist
    check(axis, [0, 0, 1], 'contact_frame', dtype)
    check(dist, -0.125, 'contact_dist', dtype)
    np.testing.assert_array_equal(first[3][pair[0], :, 2], [1, 1])
    np.testing.assert_array_equal(second[3][pair[1], :, 2], [.875, .875])


def test_no_minkowski_edge(dtype):
    dirs = np.eye(3, dtype=dtype)
    verts, normals, _ = box(dtype)
    edges = verts[np.array([[0, 1], [0, 2], [0, 4]])]
    adjacent = -dirs[np.array([[0, 1], [0, 2], [1, 2]])]
    first = (None, verts, normals, edges, adjacent)
    _, depth, _, distance, _, separated = query(first, first)
    assert not separated and np.isneginf(distance)
    check(depth, 2., 'contact_dist', dtype)


def scalar_reference(first, second):
    _, verts_a, normals_a, edges_a, adj_a = first
    _, verts_b, normals_b, edges_b, adj_b = second
    faces = [*normals_a, *-normals_b]
    distances = [max(verts_a @ axis) - min(verts_b @ axis) for axis in faces]
    depths = [value if value >= 0 else 1e6 for value in distances]
    face = np.argmin(depths)
    best = -np.inf
    center = verts_a.mean(axis=0)
    for idx_b, (edge_b, cone_b) in enumerate(zip(edges_b, adj_b, strict=True)):
        for idx_a, (edge_a, cone_a) in enumerate(zip(edges_a, adj_a, strict=True)):
            side_a, side_b = edge_a[1] - edge_a[0], edge_b[1] - edge_b[0]
            axis = np.cross(side_a, side_b)
            length = np.linalg.norm(axis)
            if length < 1e-3 * np.linalg.norm(side_a) * np.linalg.norm(side_b):
                continue
            axis /= length
            if axis @ (edge_a[0] - center) < 0:
                axis = -axis
            if min(np.linalg.lstsq(cone_a.T, axis, rcond=None)[0]) <= 0:
                continue
            if min(np.linalg.lstsq(cone_b.T, -axis, rcond=None)[0]) <= 0:
                continue
            dist = axis @ (edge_b[0] - edge_a[0])
            if dist > best:
                pair, best, edge_axis = (idx_a, idx_b), dist, axis
    return faces[face], depths[face], pair, best, edge_axis, min(distances) < 0


@pytest.fixture(scope='module')
def scene():
    source = testing.model(neuron_sim.asset('convex/convex.xml'))
    return put_model(source), source.geom('dodecahedron').id, source.geom('box1').id


def test_random_dodeca_box(dtype, scene):
    model, geom_a, geom_b = scene
    tables = make_convex(model.cast(dtype))
    hull_a, hull_b = (tables.hulls[tables.geom_convex[idx]] for idx in (geom_a, geom_b))
    rng = np.random.default_rng(2026)
    first = pose(hull_a, np.eye(3, dtype=dtype), 0)
    for _ in range(50):
        rot = rotation(rng.normal(size=3), rng.uniform(-np.pi, np.pi), dtype)
        second = pose(hull_b, rot, rng.uniform(-.5, .5, 3).astype(dtype))
        actual = query(first, second)
        expected = scalar_reference(*[tuple(item.astype(float) for item in hull) for hull in (first, second)])
        for index in (0, 1, 3, 4):
            check(actual[index], expected[index], 'contact_frame' if index in (0, 4) else 'contact_dist', dtype)
        np.testing.assert_array_equal(actual[2], expected[2])
        assert actual[5] == expected[5]


def test_padded_batch(dtype):
    hull = tetra(dtype)
    first = pose(hull, np.eye(3, dtype=dtype), 0)
    shifts = np.full((3, 4, 3), 0.123, dtype=dtype)
    shifts[..., 2] = np.arange(12, dtype=dtype).reshape(3, 4) / 3
    rotated = pose(hull, rotation([1, 2, 3], .712, dtype), 0)
    second = tuple(np.broadcast_to(item, (3, 4) + item.shape) for item in rotated)
    second = tuple(item + shifts.reshape((3, 4) + (1,) * (item.ndim - 3) + (3,)) if index in (0, 1, 3) else item
                   for index, item in enumerate(second))
    def pad(item, axis):
        extra = np.take(item, [0], axis=axis).copy()
        extra.fill(np.nan)
        return np.concatenate((item, extra), axis=axis)

    masks = {}
    for key, size in [('vert', 4), ('face', 4), ('edge', 6)]:
        for suffix in ('a', 'b'):
            masks[f'{key}_mask_{suffix}'] = np.arange(size + 1) < size
    items = [pad(item, axis) for pair, axis in zip(zip(first, second, strict=True), (-3, -2, -2, -3, -3), strict=True)
             for item in pair]
    actual = sat_gaussmap(first[1].mean(axis=0), *items, **masks)
    for row, col in np.ndindex(3, 4):
        expected = scalar_reference(first, tuple(item[row, col] for item in second))
        for index in (0, 1, 3, 4):
            field = 'contact_frame' if index in (0, 4) else 'contact_dist'
            check(actual[index][row, col], expected[index], field, dtype)
        np.testing.assert_array_equal(actual[2][row, col], expected[2])
        assert actual[5][row, col] == expected[5]


F32 = np.float32
POSES = [([0, 0, 1], .17), ([-.7228991729617509, -1.2235876935083023, .3046670203819889], -.680817026638497)]


def dot3(left, right):
    return (left[0] * right[0] + left[1] * right[1]) + left[2] * right[2]


def unit_reference(vector, old=False):
    total = dot3(vector, vector)
    if total == 0:
        return vector.copy()
    root = F32(math.sqrt(total))
    if old:
        return vector / root
    inv_root = F32(1. / float(root))
    length = F32(float(total) * float(inv_root))
    return vector * F32(1. / float(length))


def interval(vertices, axis):
    values = [dot3(vertex, axis) for vertex in vertices]
    return min(values), max(values)


def candidates(inputs, old=False):
    verts_a, verts_b, normals_a, normals_b, dirs_a, dirs_b = inputs
    axes = [*normals_a, *normals_b]
    for right in dirs_b:
        for left in dirs_a:
            cross = np.cross(left, right)
            axes.append(None if dot3(cross, cross) < 1.e-6 else unit_reference(cross, old))
    rows = {}
    for index, axis in enumerate(axes):
        if axis is not None:
            lo_a, hi_a = interval(verts_a, axis)
            lo_b, hi_b = interval(verts_b, axis)
            forward, reverse = hi_a - lo_b, hi_b - lo_a
            rows[index] = (min(forward, reverse), axis, 1 if forward <= reverse else -1)
    return rows


def reference_boxes(left, right, shift=0):
    vertices, normals, _ = box(F32)
    return vertices @ left, vertices @ right + shift, normals @ left, normals @ right, left, right


def first_winner(rows):
    best = next(iter(rows))
    for index, (candidate, _, _) in rows.items():
        incumbent = rows[best][0]
        if incumbent - candidate > 16 * np.finfo(candidate.dtype).eps * max(abs(incumbent), abs(candidate)):
            best = index
    return best


def check_box(inputs):
    rows = candidates(inputs)
    best = first_winner(rows)
    face = first_winner({index: rows[index] for index in range(12)})
    depth, axis, sign = rows[best]
    actual, direction, edge = sat_box_box(*inputs)
    np.testing.assert_array_equal(actual, axis)
    assert direction == sign
    assert edge == (best >= 12 and abs(dot3(axis, rows[face][1])) < .99)
    oriented = actual * F32(direction)
    assert interval(inputs[0], oriented)[1] - interval(inputs[1], oriented)[0] == depth
    return best, depth, oriented, edge


@pytest.mark.parametrize('common', [True, False], ids=['coincident', 'relative'])
@pytest.mark.parametrize(('axis', 'angle'), POSES)
def test_rotated_boxes(axis, angle, common):
    quat = np.empty(4)
    mujoco.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), angle)
    quat = ' '.join(map(str, quat))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <geom type="box" size="1 1 1" quat="{quat if common else '1 0 0 0'}"/>
        <body quat="{quat}"><freejoint/><geom type="box" size="1 1 1"/></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    left, right = data.geom_xmat.reshape(2, 3, 3).transpose(0, 2, 1).astype(F32)
    inputs = reference_boxes(left, right)
    _, depth, oriented, _ = check_box(inputs)
    assert depth > 0 and data.ncon > 0
    rows = candidates(inputs)
    best_face = first_winner({index: rows[index] for index in range(12)})
    for index in range(12, 21):
        if index in rows:
            right_index, left_index = divmod(index - 12, 3)
            np.testing.assert_array_equal(_unit(np.cross(left[left_index], right[right_index])), rows[index][1])
    for normal in data.contact.frame[:, :3]:
        cosines = np.abs(np.concatenate((left, right)) @ normal)
        check(F32(max(cosines)), 1, 'contact_frame', F32)
        if not common:
            check(F32(abs(normal @ rows[best_face][1])), 1, 'contact_frame', F32)
    if common:
        data.qpos[:3] = 1.75 * oriented
        mujoco.mj_forward(model, data)
        _, shifted_depth, shifted_axis, shifted_edge = check_box(
            reference_boxes(left, right, data.qpos[:3].astype(F32)))
        assert data.ncon and not shifted_edge
        for contact in data.contact:
            check(F32(contact.frame[:3] @ shifted_axis), 1, 'contact_frame', F32)
            check(shifted_depth, -contact.dist, 'contact_dist', F32)


def test_coincident_first_face():
    rng = np.random.default_rng(28)
    for _ in range(16):
        basis = rotation(rng.normal(size=3), rng.uniform(-np.pi, np.pi), F32)
        inputs = reference_boxes(basis, basis)
        best, _, _, edge = check_box(inputs)
        assert best == 0 and not edge


@pytest.mark.parametrize('offset', [0., -1.75, 2.25], ids=['tie', 'face', 'separated'])
def test_face_against_c(offset):
    basis = np.eye(3, dtype=F32)
    inputs = reference_boxes(basis, basis, F32(offset) * basis[0])
    best, depth, oriented, edge = check_box(inputs)
    assert best == 0 and not edge and depth == 2 - abs(offset)
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><geom type="box" size="1 1 1"/>
        <body pos="{offset} 0 0"><freejoint/><geom type="box" size="1 1 1"/></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert (data.ncon > 0) == (depth > 0)
    if offset and data.ncon:
        for contact in data.contact:
            np.testing.assert_array_equal(contact.frame[:3], oriented)
            assert contact.dist == -depth


def test_unique_edge():
    basis = np.eye(3, dtype=F32)
    other = rotation([1, 1, 1], np.pi / 4, F32)
    axis = unit_reference(np.cross(basis[0], other[0]))
    corner_a = np.sign(axis) * [0, 1, 1]
    corner_b = (np.sign(-other @ axis) * [0, 1, 1]) @ other
    inputs = reference_boxes(basis, other, (corner_a - corner_b - .03 * axis).astype(F32))
    best, depth, oriented, edge = check_box(inputs)
    assert best == 12 and edge
    assert all(depth < row[0] for index, row in candidates(inputs).items() if index != best)
    np.testing.assert_array_equal(oriented, axis)


@pytest.mark.parametrize('padded', [False, True])
def test_gaussmap_edge_indices(padded):
    hull = tetra(F32)
    basis = np.eye(3, dtype=F32)
    first = pose(hull, basis, 0)
    second = pose(hull, basis, F32([0, 0, 1.875]))
    expected = scalar_reference(*(tuple(item.astype(float) for item in solid) for solid in (first, second)))
    centroid = first[1].mean(axis=0)
    args, masks = [], {}
    for key, left, right in zip(('polygon', 'vert', 'face', 'edge', 'adjacent'), first, second, strict=True):
        for count, suffix, values in ((1, 'a', left), (2, 'b', right)):
            if padded:
                if key in ('vert', 'face', 'edge'):
                    masks[f'{key}_mask_{suffix}'] = np.arange(count + len(values)) >= count
                values = np.concatenate((np.full_like(values[:count], np.nan), values))
            args.append(values)
    face, depth, pair, distance, axis, separated = sat_gaussmap(centroid, *args, **masks)
    np.testing.assert_array_equal(face, expected[0])
    assert depth == interval(first[1], face)[1] - interval(second[1], face)[0]
    assert not separated and depth > -distance
    np.testing.assert_array_equal(pair, np.array(expected[2]) + ([1, 2] if padded else 0))
    edge_a, edge_b = first[3][expected[2][0]], second[3][expected[2][1]]
    cross = np.cross(unit_reference(edge_a[0] - edge_a[1]), unit_reference(edge_b[0] - edge_b[1]))
    outward = unit_reference(cross) * np.sign(cross[2])
    np.testing.assert_array_equal(axis, outward)
    assert distance == interval(second[1] - edge_a[0], outward)[0] - interval(first[1] - edge_a[0], outward)[1]
    check(distance, -.125, 'contact_dist', F32)


def test_zero_and_rounding():
    vectors = np.array([[-0., 0., 0.], [1e-30, -1e-30, 0], [1e-16, 0, 0], [1, 2, 3], [1, .1, -.9]], dtype=F32)
    expected = np.stack([unit_reference(vector) for vector in vectors])
    actual = _unit(vectors)
    np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
    assert np.any(actual != np.stack([unit_reference(vector, old=True) for vector in vectors]))


def test_float64_remains_component_division():
    vectors = np.random.default_rng(28).normal(size=(7, 4, 3))
    vectors[0, 0] = 0
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    expected = vectors / np.where(length == 0, 1, length)
    np.testing.assert_array_equal(_unit(vectors).view('u8'), expected.view('u8'))


def probe(specs, operations, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.convex_ccd.convex import kernel as _convex
    from neuron_sim.contact.convex_ccd.convex_sat import kernel as _convex_sat
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    inputs = [cx.temp(*spec) for spec in specs]
    offset = 0
    outputs = []
    for operation in operations:
        if operation == 'box':
            index = cx.temp(1, 1, nl.int32)
            outputs.extend(_convex_sat.emit_sat_box_box(cx, *inputs[offset:offset + 6], axis_index=index))
            outputs.append(index)
            offset += 6
        else:
            outputs.extend(_convex_sat.emit_sat_gaussmap(cx, inputs[offset], None, None,
                                                         *inputs[offset + 1:offset + 15]))
            offset += 15
    assert offset == len(specs)
    indices = tuple(tile.slot for tile in outputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(specs) + len(indices)

    @nki.jit
    def kernel(data):
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        start = 0
        for index in range(len(specs)):
            count = specs[index][0] * specs[index][1]
            nisa.dma_copy(dst=slots[index].reshape((128, group, count)), src=data[:, :, start:start + count])
            start += count
        _convex.execute_ops(slots, ops)
        result = []
        for index in indices:
            dest = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            result.append(dest)
        return tuple(result)

    return kernel, cx


def boxes(count, case):
    verts, normals, dirs = box(np.float32)
    rows = []
    rng = np.random.default_rng(77)
    for index in range(count):
        angle = .17 if case == 'rotated' or case == 'mixed' and index % 3 == 0 else 0.
        orient = rotation([0, 0, 1], angle, np.float32)
        if case == 'coincident':
            orient = rotation(rng.normal(size=3), rng.uniform(-3, 3), np.float32)
        if case == 'division':
            orient = rotation([-.7228991729617509, -1.2235876935083023, .3046670203819889],
                              -.680817026638497, np.float32)
        other = orient
        shift = np.zeros(3, 'f')
        if case == 'edge':
            other = rotation([1, 1, 1], np.pi / 4, np.float32)
            axis = np.cross(dirs[0], other[0])
            axis /= np.linalg.norm(axis)
            shift = (np.sign(axis) * [0, 1, 1] - (np.sign(-other @ axis) * [0, 1, 1]) @ other - .03 * axis).astype('f')
        if case == 'mixed' and index % 3:
            shift[index % 3] = (-1)**index * (1 + index / 10)
        rows.append((verts @ orient, verts @ other + shift, normals @ orient, normals @ other, orient, other))
    args = [np.stack(field) for field in zip(*rows, strict=True)]
    indices = []
    for row in rows:
        scores = candidates(row)
        indices.append(first_winner(scores))
    expected = (*numpy_ref.sat_box_box(*args), np.asarray(indices))
    if case in ('tie', 'rotated', 'division', 'coincident'):
        np.testing.assert_array_equal(indices, np.zeros(count))
        np.testing.assert_array_equal(expected[0], args[2][:, 0])
        assert not expected[2].any()
    if case == 'edge':
        assert expected[2].all()
    return [value.swapaxes(-2, -1) for value in args], expected, ('contact_frame', None, None, None)


def hulls(case, count):
    hull_a = hull_b = tetra(np.float32)
    if case in ('random', 'mesh_tetra'):
        source = testing.model(neuron_sim.asset('convex/convex.xml'))
        model = make_convex(loader.put_model(source).cast(np.float32))
        names = ('dodecahedron', 'box1') if case == 'random' else ('tetrahedron', 'tetrahedron')
        hull_a, hull_b = (model.hulls[model.geom_convex[source.geom(name).id]] for name in names)
    rng = np.random.default_rng(2026)
    first = pose(hull_a, np.eye(3, dtype='f'), 0.)
    rows = []
    for _ in range(count):
        orient = np.eye(3, dtype='f')
        shift = np.array([0, 0, 1.875], 'f')
        if case in ('face', 'separated'):
            orient *= -1
            normal = first[2][0]
            shift = (2 * (first[1] @ normal).max() + (.25 if case == 'separated' else -.125)) * normal
        if case in ('random', 'padded', 'no_edge', 'mesh_tetra'):
            orient = rotation(rng.normal(size=3), rng.uniform(-np.pi, np.pi), np.float32)
            shift = rng.uniform(-.5, .5, 3).astype('f')
        second = pose(hull_b, orient, shift)
        tables = (field for pair in zip(first[1:], second[1:], strict=True) for field in pair)
        rows.append((first[1].mean(axis=0), *tables))
    args = [np.stack(values) for values in zip(*rows, strict=True)]
    masks = [np.ones(value.shape[:2], bool) for value in args[1:7]]
    if case == 'padded':
        padding = (1, 2, 32, 1, 32, 2, 32, 2)
        args[1:] = [np.pad(value, ((0, 0), (pad, 0), *((0, 0),) * (value.ndim - 2)), constant_values=np.nan)
                    for value, pad in zip(args[1:], padding, strict=True)]
        masks = [np.pad(mask, ((0, 0), (pad, 0))) for mask, pad in zip(masks, padding[:6], strict=True)]
    if case == 'no_edge':
        masks[-1][:] = False
    expected = numpy_ref.sat_gaussmap(args[0], None, None, *args[1:], *masks[:4], masks[4][:, None, :], masks[5])
    if case == 'separated':
        assert expected[-1].all()
    fields = [args[0][:, :, None], *(value.reshape(count, len(value[0]), -1).swapaxes(-2, -1) for value in args[1:]),
              *(mask[:, None, :] for mask in masks)]
    return fields, expected, ('contact_frame', 'contact_dist', None, 'contact_dist', 'contact_frame', None)


def kernel_check(cases, group=1, folder=None):
    import nki

    from tests.support import kernel_contract_checks as _testing

    arrays, expected, fields = (sum((list(case[index]) for case in cases.values()), []) for index in range(3))
    count = len(arrays[0])
    kernel, cx = probe(tuple(value.shape[1:] for value in arrays), tuple(cases), group)
    data = np.concatenate([value.reshape(count, -1) for value in arrays], axis=1).astype('f')
    for start in range(0, count, 128 * group):
        used = min(count - start, 128 * group)
        padded = np.resize(data[start:start + used], (128, group, data.shape[1]))
        if folder is None:
            with _testing.simulator_only():
                actual = nki.simulate(kernel)(padded)
                if used < 128 * group:
                    padded.reshape(128 * group, -1)[used:] = 0
                    changed = nki.simulate(kernel)(padded)
                    for old, new in zip(actual, changed, strict=True):
                        np.testing.assert_array_equal(old.reshape(128 * group, -1)[:used],
                                                      new.reshape(128 * group, -1)[:used])
        else:
            compiler = compiled.fresh()
            neff, actual = compiler.compile_trn2(kernel, padded, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size
        for output, ref, field in zip(actual, expected, fields, strict=True):
            got = output.reshape(-1, *ref.shape[1:])[:used]
            want = ref[start:start + used]
            if field is None:
                assert got.dtype == np.int32
                np.testing.assert_array_equal(got, want)
            else:
                np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
                finite = ~np.isneginf(want)
                _testing.assert_kernel_fields('narrowphase_box_box', '*', {field: got[finite]}, {field: want[finite]})


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count', 'group'), [('tie', 1, 1), ('rotated', 1, 1), ('edge', 7, 1),
                                                      ('mixed', 129, 1), ('mixed', 129, 4), ('coincident', 128, 1)])
def test_box(case, count, group):
    kernel_check({'box': boxes(count, case)}, group)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['face', 'edge', 'separated', 'padded', 'random', 'mesh_tetra', 'no_edge'])
def test_gauss(case, compiled, tmp_path):
    kernel_check({'gauss': hulls(case, 128 if case == 'random' else 7)}, folder=tmp_path if compiled else None)


def combined_boxes(count):
    batches = [boxes(size, case) for size, case in ((1, 'division'), (1, 'edge'), (1, 'tie'), (7, 'mixed'),
                                                     (count - 10, 'coincident'))]
    box_inputs, box_results = ([np.concatenate(values) for values in zip(*(case[index] for case in batches),
                                                                        strict=True)] for index in range(2))
    return box_inputs, box_results, batches[0][2]


@pytest.mark.compiled
@pytest.mark.parametrize('group', [1, 4])
def test_combined(tmp_path, group):
    count = 128 if group == 1 else 129
    kernel_check({'box': combined_boxes(count), 'gauss': hulls('edge', count)}, group, folder=tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [128, 129])
def test_combined_rounding(count, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    fields = combined_boxes(count)[0]
    args = [field.swapaxes(-2, -1) for field in fields]
    axis, sign, edge, index, depth = numpy_ref._box_query(*args)
    _, gauss, names = hulls('edge', count)
    monkeypatch.setattr(numpy_ref, '_rsqrt32', lambda value: (1 / np.sqrt(value.astype('d'))).astype('f'))
    axis_b, sign_b, edge_b, index_b, depth_b = numpy_ref._box_query(*args)
    np.testing.assert_array_equal(index, index_b)
    np.testing.assert_array_equal(edge, edge_b)
    np.testing.assert_array_equal(sign, sign_b)
    _testing.assert_kernel_fields('narrowphase_box_box', '*', {'contact_frame': axis, 'contact_dist': depth},
                                 {'contact_frame': axis_b, 'contact_dist': depth_b})
    for original, rounded, name in zip(gauss, hulls('edge', count)[1], names, strict=True):
        if name is None:
            np.testing.assert_array_equal(original, rounded)
        else:
            _testing.assert_kernel_fields('narrowphase_box_box', '*', {name: rounded}, {name: original})


def test_perturbed_overlaps():
    fields, results, _ = combined_boxes(129)
    scores = np.full((129, 21), np.inf, dtype='f')
    for env, row in enumerate(zip(*(field.swapaxes(-2, -1) for field in fields), strict=True)):
        for slot, (depth, _, _) in candidates(row).items():
            scores[env, slot] = depth
    rng = np.random.default_rng(125)
    eps = np.finfo(np.float32).eps
    for _ in range(8):
        factors = 1 + (4 * eps) * rng.uniform(-1, 1, scores.shape).astype('f')
        np.testing.assert_array_equal(numpy_ref._winner(scores * factors), results[3])


@pytest.mark.simulator
def test_face_chain_across_blocks():
    fields, expected, names = hulls('edge', 1)
    fields[1][:] = np.array([1, 0, 0])[:, None]
    fields[2][:] = 0
    costs = np.ones(34, dtype='f')
    costs[[0, 32, 33]] = .5 * (1 - np.array([0, 12, 24], dtype='f') * np.finfo('f').eps)
    fields[3] = np.stack((costs, np.sqrt(1 - costs**2), np.zeros_like(costs)))[None]
    fields[3][:, 1, 33] *= -1
    fields[4][:] = np.array([-1, 0, 0])[:, None]
    fields[11] = np.ones((1, 1, len(costs)), dtype=bool)
    expected = (fields[3][:, :, 33], costs[33:34], *expected[2:-1], np.zeros(1, bool))
    kernel_check({'gauss': (fields, expected, names)})


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_rounded_division(compiled, tmp_path):
    kernel_check({'box': boxes(1, 'division')}, folder=tmp_path if compiled else None)


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv

    inputs = boxes(1, 'rotated')[0] + hulls('random', 1)[0]
    specs = tuple(value.shape[1:] for value in inputs)
    for group in (1, 4):
        _, cx = probe(specs, ('box', 'gauss'), group)
        assert cx.peak <= _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='bytes/partition'):
        probe(specs, ('box', 'gauss'), 128)
