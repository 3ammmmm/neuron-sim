"""Compare all external mesh fields after both NKI and compiled execution.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.export.render_deformed_mesh.reference import render_deformed_mesh
from neuron_sim.render.export.render_deformed_mesh.reference import render_deformed_mesh as kernel_reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3], [1, 0, 0], [-2, 4, 1]], dtype)
    local = np.repeat(points[None], count, axis=0)
    local[:, 2, 2] = np.arange(count) / 64
    tri = np.array([[0, 1, 2], [0, 3, 1], [0, 1, 4], [3, 3, 5]], np.int32)
    transform = np.broadcast_to(np.eye(4, dtype=dtype), (count, 3, 4, 4)).copy()
    transform[:, 1, :3] = [[0, -3, 0, 1], [2, 0, 0, -2], [0, 0, -0.5, 4]]
    transform[:, 2, :3] = [[1, 0.5, 0, -3], [0, 1, 0.25, 3], [0.5, 0, 2, 1]]
    transform[:, 0, 0, 3] = np.arange(count) / 16
    return local, tri, transform


def reference(local, tri, transform, enabled):
    shape = transform.shape[:2]
    position = np.zeros((*shape, *local.shape[1:]))
    normal = np.zeros_like(position)
    bounds = np.zeros((*shape, 6))
    faces = np.zeros((*shape, len(tri)), bool)
    for env, instance in np.ndindex(shape):
        if not enabled[env, instance]:
            continue
        points = position[env, instance]
        for vertex, point in enumerate(local[env]):
            points[vertex] = transform[env, instance, :3] @ np.append(point.astype(float), 1)
        for axis, coords in enumerate(points.T):
            radius = (max(coords) - min(coords)) / 2
            bounds[env, instance, axis] = min(coords) + radius
            bounds[env, instance, axis + 3] = radius
        for face, indices in enumerate(tri):
            origin, end, last = points[indices]
            left, right = end - origin, last - origin
            vector = np.array([left[row] * right[col] - left[col] * right[row]
                               for row, col in ((1, 2), (2, 0), (0, 1))])
            if vector.any():
                faces[env, instance, face] = True
                for vertex in indices:
                    normal[env, instance, vertex] += vector
        for vector in normal[env, instance]:
            if vector.any():
                vector /= np.sqrt(vector @ vector)
    return position, normal, bounds, enabled, faces, normal.any(axis=-1)


def check(local, tri, transform, visible=None, enabled=None):
    if enabled is None:
        enabled = np.ones(transform.shape[:2], bool) if visible is None else visible
    expected = reference(local, tri, transform, enabled)
    result = render_deformed_mesh(local, tri, transform, visible)
    for actual, target in zip(result, expected, strict=True):
        assert actual.flags.c_contiguous and actual.shape == target.shape
        if target.dtype == bool:
            assert actual.dtype == bool
            np.testing.assert_array_equal(actual, target)
        else:
            assert actual.dtype == local.dtype
            ratio = np.abs(actual - target) / ((np.abs(target) + 1) * 16 * np.finfo(local.dtype).eps)
            assert np.all(ratio <= 1), ratio.max()
            assert not actual[~enabled].any()
    assert not result.normal[~result.normal_valid].any()
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rows', [3, 4])
def test_batched_instances(dtype, count, rows):
    local, tri, transform = scene(dtype, count)
    visible = np.ones((count, 3), bool)
    visible[1::3, 1] = False
    check(local[::-1], tri, transform[::-1, :, :rows], visible)


def test_column_major_inputs(dtype):
    local, tri, transform = scene(dtype, 7)
    transform[:, 0, :2, :2] = [[0.6, -0.8], [0.8, 0.6]]
    check(np.asfortranarray(local), tri[:2], np.asfortranarray(transform))


def test_area_weight_and_reflection(dtype):
    result = check(*scene(dtype))
    np.testing.assert_array_equal(result.face_valid[0, 0], [True, True, False, False])
    np.testing.assert_array_equal(result.normal_valid[0, 0], [True, True, True, True, False, False])
    np.testing.assert_array_equal(result.normal[0, 1, 2], [0, 0, 1])
    np.testing.assert_array_equal(result.normal[0, 1, 3], [1, 0, 0])
    np.testing.assert_array_equal(result.world_aabb[0, 0], [0, 2, 1.5, 2, 2, 1.5])


def test_consecutive_deformation(dtype):
    local, tri, transform = scene(dtype, 7)
    before = check(local, tri, transform)
    local[:, 2] = [1, 2, -4]
    local[:, 3] = [0, 0, 0]
    after = check(local, tri, transform)
    assert not np.array_equal(before.normal, after.normal)
    assert not np.array_equal(before.world_aabb, after.world_aabb)
    local[:] = 2
    collapsed = check(local, tri, transform)
    assert not collapsed.normal_valid.any() and not collapsed.world_aabb[..., 3:].any()


def test_invalid_rows(dtype):
    local, tri, transform = scene(dtype, 7)
    transform[0, 1, :, 2] = 0
    transform[1, 2, 0, 3] = np.inf
    transform[2, 0, 3, 1] = 1
    local[3, 5, 1] = np.nan
    visible = np.ones((7, 3), bool)
    visible[4] = False
    enabled = visible.copy()
    enabled[[0, 1, 2], [1, 2, 0]] = False
    enabled[3] = False
    with np.errstate(all='raise'):
        check(local, tri, transform, visible, enabled)


@pytest.mark.parametrize('case', ['opposite', 'collinear', 'no_faces', 'no_vertices', 'no_instances'])
def test_empty_or_cancelled(dtype, case):
    local, tri, transform = scene(dtype)
    enabled = np.ones((1, 3), bool)
    if case == 'opposite':
        tri = np.array([[0, 1, 2], [0, 2, 1]])
    elif case == 'collinear':
        tri = tri[2:]
    elif case == 'no_instances':
        transform = transform[:, :0]
        enabled = enabled[:, :0]
    else:
        tri = tri[:0]
        if case == 'no_vertices':
            local = local[:, :0]
            enabled[:] = False
    result = check(local, tri, transform, enabled=enabled)
    assert not result.normal_valid.any()


@pytest.mark.parametrize('tri', [[[-1, 0, 1]], [[0, 1, 6]], [[0.0, 1, 2]], [[0, 1]]])
def test_bad_topology(tri):
    local, _, transform = scene(np.float32)
    with pytest.raises(ValueError):
        render_deformed_mesh(local, np.asarray(tri), transform)


def _scene(case):
    count = {'single': 1, 'tail': 129, 'grouped': 129}.get(case, 7)
    points = [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3], [-4, 6, -2], [1, 0, 0], [1, 1, 2]]
    local = np.broadcast_to(np.array(points, np.float32), (count, 7, 3)).copy()
    local[:, 2, 2] = np.arange(count) / 32
    tri = np.array([[0, 1, 2], [0, 3, 1], [3, 2, 6], [1, 1, 3], [0, 5, 1]], np.int32)
    instances = 3 if case == 'instances' else 1
    world = np.broadcast_to(np.eye(4, dtype=np.float32), (count, instances, 4, 4)).copy()
    world[:, :, 0, 3] = np.arange(count)[:, None] / 8
    visible = np.ones((count, instances), bool)
    if case == 'instances':
        world[:, 1, :3] = [[0, -3, 0, 2], [2, 0, 0, -1], [0, 0, -.5, 4]]
        world[:, 2, :3] = [[1, .5, 0, 1], [0, 1, .25, 1], [.5, 0, 2, -3]]
        visible[1::2, 1] = False
        visible[::3, 0] = False
    elif case == 'affine':
        world = world[:, :, :3]
        world[:, 0, :3, :3] = [[.6, -.8, .125], [.8, .6, 0], [0, 0, -2]]
        local = np.asfortranarray(local[::-1])
        tri = tri[:4]
    elif case == 'cancel':
        tri = np.array([[0, 1, 2], [0, 2, 1]], np.int64)
    elif case == 'collapsed':
        local[:] = [2, -1, 5]
    elif case == 'degenerate':
        tri = tri[3:]
    elif case == 'invalid':
        world[0, 0, 0, 3] = np.inf
        world[1, 0, 2] = world[1, 0, 0]
        world[2, 0, 3, 1] = 1
        local[3, 4, 1] = np.nan
        visible[4] = False
        world[5, 0, 3, 3] = 0
    elif case == 'hidden':
        visible[:] = False
    elif case in ('no_faces', 'empty', 'point'):
        tri = tri[:0]
        local = local[:, :{'no_faces': 7, 'empty': 0, 'point': 1}[case]]
    elif case == 'scale':
        local *= np.array([1e-12, 1e12, 1e-8, 1e8, .5, 2, 1], np.float32)[:, None, None]
        world[..., 0, 3] = 0
    elif case == 'random':
        rng = np.random.default_rng(143)
        local = rng.normal(size=local.shape).astype(np.float32)
        world[:, 0, :3, :3] += rng.normal(scale=.15, size=(count, 3, 3)).astype(np.float32)
    elif case in ('tail', 'grouped'):
        visible[::5] = False
    return local, tri, world, visible


def _check(result, expected):
    assert result._fields == expected._fields
    for name, actual, target in zip(result._fields, result, expected, strict=True):
        assert actual.flags.c_contiguous and actual.shape == target.shape and actual.dtype == target.dtype
        if target.dtype == np.bool_:
            np.testing.assert_array_equal(actual, target, err_msg=name)
        else:
            limit = (np.abs(target.astype(float)) + 1) * 16 * np.finfo(np.float32).eps
            ratio = np.abs(actual.astype(float) - target) / limit
            assert np.all(ratio <= 1), (name, ratio.max())
            np.testing.assert_array_equal(actual[~expected.valid], 0)
    np.testing.assert_array_equal(result.normal[~expected.normal_valid], 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', [
    'single', 'tail', 'grouped', 'instances', 'affine', 'cancel', 'collapsed', 'degenerate', 'invalid',
    'hidden', 'no_faces', 'empty', 'point', 'scale', 'random', 'frames',
])
def test_mesh(level, case, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_deformed_mesh import kernel as mesh
    local, tri, world, visible = _scene(case)
    program = mesh.build(vertices=local.shape[1], tri=tri, G=2 if case == 'grouped' else 1)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    calls = 0
    if level == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(*args):
        nonlocal calls
        calls += 1
        if level == 'nki':
            outputs = program.simulate_batch(*args)
        else:
            folder = tmp_path / str(calls)
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        for mask in outputs[3:]:
            assert mask.dtype == np.int32 and np.all((mask == 0) | (mask == 1))
        return outputs

    def frame():
        expected = kernel_reference(local, tri, world, visible)
        result = program.run(local, world, visible, launch)
        _check(result, expected)
        return result

    first = frame()
    if case == 'frames':
        local[:, 2] = [1, 2, -4]
        local[:, 3] = 0
        world[:, 0, 1, 3] = 8
        visible[1::2] = False
        second = frame()
        for before, after in zip(first, second, strict=True):
            assert not np.array_equal(before, after)
    if case == 'instances':
        empty = program.run(local, world[:, :0], None, launch)
        _check(empty, kernel_reference(local, tri, world[:, :0]))
    assert calls == (1 + (case == 'frames')) * world.shape[1] * ((len(local) - 1) // (128 * program.G) + 1)
