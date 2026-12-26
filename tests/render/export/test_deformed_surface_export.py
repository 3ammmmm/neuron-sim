"""Compare both NKI execution levels with the reference, including physical static attributes.
"""

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.render.export.deformed_surface_export.reference import deformed_surface_export
from neuron_sim.render.export.deformed_surface_export.reference import deformed_surface_export as reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def folded(dtype, count=1):
    nodes = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3], [9, 9, 9]], dtype)
    tri = np.array([[0, 1, 2], [1, 0, 3]], np.int32)
    uv = np.array([[[0, 0], [1, 0], [0, 1]], [[1, 0], [0, 0], [0, -1]]], dtype)
    return np.tile(nodes, (count, 1, 1)), tri, np.zeros_like(tri), uv, np.zeros_like(tri)


def assemble(nodes, tri, groups, uv, seam):
    normals = np.zeros((len(nodes), tri.size, 3))
    tangents = np.zeros_like(normals)
    signs = np.zeros(normals.shape[:2])
    faces = np.zeros((len(nodes), len(tri)), bool)
    for env, points in enumerate(nodes.astype(float)):
        areas = defaultdict(lambda: np.zeros(3))
        corners = []
        for face, indices in enumerate(tri):
            origin, second, third = points[indices]
            left, right = second - origin, third - origin
            area = np.array([left[row] * right[col] - right[row] * left[col]
                             for row, col in ((1, 2), (2, 0), (0, 1))])
            if not np.isfinite(area).all() or not area.any():
                continue
            faces[env, face] = True
            affine = np.column_stack((uv[face], np.ones(3)))
            gradient = None
            if np.isfinite(affine).all() and np.linalg.det(affine):
                gradient = np.linalg.solve(affine, points[indices])[:2]
            for corner, node in enumerate(indices):
                group = groups[face] if groups.ndim == 1 else groups[face, corner]
                key = (node, group)
                areas[key] += area
                chart = (key, seam[face, corner], tuple(uv[face, corner]))
                corners.append((3 * face + corner, chart, gradient))

        charts = defaultdict(list)
        for slot, chart, gradient in corners:
            total = areas[chart[0]]
            if not total.any():
                continue
            axis = total / np.linalg.norm(total)
            normals[env, slot] = axis
            if gradient is not None:
                side = np.sign(np.linalg.det(np.vstack((gradient, axis))))
                if side:
                    charts[chart, side].append((slot, gradient))
        for members in charts.values():
            total = sum(gradient for _, gradient in members)
            for slot, _ in members:
                axis = normals[env, slot]
                projected = (np.eye(3) - np.outer(axis, axis)) @ total.T
                sign = np.sign(np.linalg.det(np.column_stack((projected, axis))))
                if sign:
                    tangents[env, slot] = projected[:, 0] / np.linalg.norm(projected[:, 0])
                    signs[env, slot] = sign
    return normals, tangents, signs, faces


def check(nodes, tri, groups, uv, seam):
    normal, tangent, signs, faces = assemble(nodes, tri, groups, uv, seam)
    result = deformed_surface_export(nodes, tri, groups, uv, seam)
    assert all(field.flags.c_contiguous for field in result)
    for actual, expected in ((result.node_id, tri.ravel()), (result.position, nodes[:, tri.ravel()]),
                             (result.uv, uv.reshape(-1, 2)), (result.face_valid, faces),
                             (result.normal_valid, normal.any(axis=-1)), (result.tangent_valid, signs != 0),
                             (result.handedness, signs.astype(nodes.dtype))):
        np.testing.assert_array_equal(actual, expected, strict=True)
    for actual, expected in ((result.normal, normal), (result.tangent, tangent)):
        assert actual.dtype == nodes.dtype and actual.shape == expected.shape
        np.testing.assert_array_equal(actual[~expected.any(axis=-1)], 0)
        bound = 16 * np.finfo(nodes.dtype).eps * (1 + np.abs(expected))
        ratio = (np.abs(actual.astype(float) - expected) / bound).max(initial=0)
        assert ratio <= 1
    return result


def test_plane(dtype):
    nodes, tri, groups, uv, seam = folded(dtype)
    nodes[0, 3] = [2, -1, 0]
    result = check(nodes, tri, groups, uv, seam)
    np.testing.assert_array_equal(result.normal[0], [[0, 0, 1]] * 6)
    np.testing.assert_array_equal(result.tangent[0], [[1, 0, 0]] * 6)


def test_area_weighted_fold(dtype):
    result = check(*folded(dtype))
    assert result.normal[0, 0, 1] > 2 * result.normal[0, 0, 2] > 0


@pytest.mark.parametrize('per_corner', [False, True])
def test_sharp_edge(dtype, per_corner):
    nodes, tri, groups, uv, seam = folded(dtype)
    if per_corner:
        groups[1, 1] = 91
    else:
        groups = np.array([2**60, 2**60 + 1], np.uint64)
    result = check(nodes, tri, groups, uv, seam)
    np.testing.assert_array_equal(result.normal[0, [0, 4]], [[0, 0, 1], [0, 1, 0]])
    assert bool(result.normal[0, 1, 1]) == per_corner


@pytest.mark.parametrize('split', ['none', 'label', 'uv', 'mirror'])
def test_texture_chart(dtype, split):
    nodes, tri, groups, uv, seam = folded(dtype)
    uv[1] = [[0, 1], [0, 0], [1, 0]]
    if split == 'label':
        seam[1, 1] = 720
    elif split == 'uv':
        uv[1] += 2
    elif split == 'mirror':
        uv[1, 2, 0] = -1
    result = check(nodes, tri, groups, uv, seam)
    np.testing.assert_array_equal(result.normal[0, 0], result.normal[0, 4])
    assert np.array_equal(result.tangent[0, 0], result.tangent[0, 4]) == (split == 'none')
    assert result.handedness[0, 4] == (-1 if split == 'mirror' else 1)


@pytest.mark.parametrize('fault', ['collinear', 'repeat', 'nan', 'uv', 'cancel'])
def test_degenerate_neighbour(dtype, fault):
    nodes, tri, groups, uv, seam = folded(dtype)
    if fault == 'collinear':
        nodes[0, 3] = [4, 0, 0]
    elif fault == 'repeat':
        tri[1, 2] = 1
    elif fault == 'nan':
        nodes[0, 3, 0] = np.nan
    elif fault == 'uv':
        uv[1, 2] = [2, 0]
    else:
        tri[1, 2] = 2
    result = check(nodes, tri, groups, uv, seam)
    assert not result.tangent_valid[0, 3:].any()
    if fault != 'cancel':
        assert result.tangent_valid[0, :3].all()


@pytest.mark.parametrize('count', [7, 129])
def test_continuous_deformation_and_local_flip(dtype, count):
    nodes, tri, groups, uv, seam = folded(dtype, count)
    offset = np.arange(count, dtype=dtype) / 128
    nodes[:, 2, 0] = offset
    nodes[:, 1, 2] = offset / 4
    for height in (-1, 0, 1, 2):
        nodes[:, 3, 1] = height * (2 + offset)
        nodes[:, 3, 2] = 0
        result = check(nodes, tri, groups, uv, seam)
        np.testing.assert_array_equal(result.handedness[:, 0], -1 if height > 0 else 1)
        np.testing.assert_array_equal(result.handedness[:, 4], int(height != 0))


def test_mixed_batch(dtype):
    nodes, tri, groups, uv, seam = folded(dtype, 129)
    rng = np.random.default_rng(54)
    nodes += rng.uniform(-0.25, 0.25, nodes.shape).astype(dtype)
    nodes[::5, 3] = nodes[::5, 0]
    uv[1] = [[0, 1], [0, 0], [1, 0]]
    check(np.asfortranarray(nodes), tri, groups, uv, seam)


def test_empty_topology(dtype):
    nodes, tri, groups, uv, seam = folded(dtype)
    check(nodes[:, :0], tri[:0], groups[:0], uv[:0], seam[:0])


def test_invalid_inputs(dtype):
    nodes, tri, groups, uv, seam = folded(dtype)
    with pytest.raises(TypeError):
        deformed_surface_export(nodes, tri, groups, uv.astype(int), seam)
    with pytest.raises(ValueError):
        deformed_surface_export(nodes, tri, groups[:, :2], uv, seam)
    for bad in (-1, nodes.shape[1]):
        tri[0, 1] = bad
        with pytest.raises(ValueError):
            deformed_surface_export(nodes, tri, groups, uv, seam)


CASES = ('plane', 'fold', 'crease', 'corner', 'seam', 'shift', 'mirror', 'flip', 'collapse', 'repeat',
         'cancel', 'bad_uv', 'nan', 'inf', 'skew', 'mixed', 'fan')


def scene(case, count):
    nodes = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3], [-1, 1, 2]], np.float32),
                    (count, 1, 1))
    tri = np.array([[0, 1, 2], [1, 0, 3]], np.int32)
    uv = np.array([[[0, 0], [1, 0], [0, 1]], [[0, 1], [0, 0], [1, 0]]], np.float32)
    if case == 'fan':
        tri = np.vstack((tri, np.array([[0, 2, 4]], np.int32)))
        uv = np.concatenate((uv, uv[:1]))
    smooth = np.zeros_like(tri)
    seam = np.zeros(tri.shape, np.int64)
    if case == 'plane':
        nodes[:, 3] = [2, -1, 0]
        uv[1] = [[1, 0], [0, 0], [1, -1]]
    elif case == 'crease':
        smooth = np.array([0, -9])
    elif case == 'corner':
        smooth[1, 1] = 13
    elif case == 'seam':
        seam[1, 1] = 2**40
    elif case == 'shift':
        uv[1] += 4
    elif case == 'mirror':
        uv[1, 2, 0] = -1
    elif case == 'flip':
        nodes[:, 3] = [1, 2, 0]
    elif case == 'collapse':
        nodes[::2, 3] = [5, 0, 0]
    elif case == 'repeat':
        tri[1, 2] = 1
    elif case == 'cancel':
        tri[1, 2] = 2
    elif case == 'bad_uv':
        uv[1, 2] = [0, 2]
    elif case in ('nan', 'inf'):
        nodes[::2, 3, 0] = float(case)
    elif case == 'skew':
        uv[1] = [[.2, 1.3], [0, 0], [1.1, -.35]]
    elif case == 'mixed':
        nodes += np.random.default_rng(154).uniform(-.23, .23, nodes.shape).astype(np.float32)
        nodes[::5, 3] = nodes[::5, 0]
        nodes[-1, 3] = [1, 2, .5]
    return nodes, tri, smooth, uv, seam


def kernel_check(actual, expected):
    for name in expected._fields:
        got, target = getattr(actual, name), getattr(expected, name)
        if name not in ('normal', 'tangent'):
            np.testing.assert_array_equal(got, target, strict=True, err_msg=name)
            continue
        assert got.shape == target.shape and got.dtype == target.dtype
        np.testing.assert_array_equal(got[~getattr(expected, name + '_valid')], 0)
        target = target.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target))
        ratio = np.max(np.abs(got - target) / bound, initial=0)
        assert ratio <= 1


def compiled(program, data, directory):
    from neuron_sim.render.export.deformed_surface_export import kernel as surface
    tools = compiled_support.namespace()
    batches = []
    for index, args in enumerate(program.batches(data)):
        folder = directory / str(index)
        folder.mkdir(parents=True)
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    fields = []
    for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
        assert raw.dtype == (np.int32 if host.dtype.kind in 'biu' else np.float32)
        if host.dtype == np.bool_:
            assert np.isin(raw, [0, 1]).all()
        if name in ('uv', 'node_id'):
            np.testing.assert_array_equal(raw, np.broadcast_to(raw[0], raw.shape))
            raw = raw[0]
        fields.append(raw.astype(host.dtype, copy=False))
    return surface.DeformedSurfaceExport(*fields)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiler', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_export(case, level, tmp_path):
    import nki
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.deformed_surface_export import kernel as surface
    count = 129 if case == 'mixed' else (1 if case in ('plane', 'fold') else 7)
    args = scene(case, count)
    expected = reference(*args)
    if level == 'nki':
        with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
            actual = surface.deformed_surface_export(*args)
        assert simulate.call_count == (count + 127) // 128
    else:
        model, data = surface.bind(*args)
        program = surface.build(model)
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        actual = compiled(program, data, tmp_path)
    kernel_check(actual, expected)
    if case == 'plane':
        np.testing.assert_array_equal(actual.handedness, 1)
        np.testing.assert_array_equal(actual.node_id, [0, 1, 2, 1, 0, 3])
        np.testing.assert_array_equal(actual.normal[..., :2], 0)
        np.testing.assert_array_equal(actual.tangent[..., 1:], 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiler', marks=pytest.mark.compiled)])
def test_new_frame(level, tmp_path):
    from neuron_sim.render.export.deformed_surface_export import kernel as surface
    args = scene('fold', 7)
    model, data = surface.bind(*args)
    program = surface.build(model, G=2)
    for frame in range(2):
        if frame:
            data.nodes[:, 3, 1] = np.arange(7) - 3
            data.nodes[:, 3, 2] = 0
        if level == 'compiler':
            actual = compiled(program, data, tmp_path / str(frame))
        else:
            result = program.simulate(data)
            actual = surface.DeformedSurfaceExport(result.position, result.normal, result.tangent, result.handedness,
                                                   result.uv[0], result.node_id[0], result.face_valid,
                                                   result.normal_valid, result.tangent_valid)
        kernel_check(actual, reference(*args))
        if frame:
            np.testing.assert_array_equal(actual.face_valid[:, 1], np.arange(7) != 3)
            assert actual.handedness[-1, 0] == -1


@pytest.mark.simulator
def test_nki_empty():
    from neuron_sim.render.export.deformed_surface_export import kernel as surface
    args = tuple(array[:, :0] if index == 0 else array[:0] for index, array in enumerate(scene('fold', 1)))
    kernel_check(surface.deformed_surface_export(*args), reference(*args))
