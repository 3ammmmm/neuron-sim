"""Full external morph records against the reference in both simulator paths."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.export.render_morph_targets.reference import render_morph_targets
from neuron_sim.render.export.render_skinning.reference import deform
from tests.support.chip_probe import resources
from tests.support.compiled import namespace


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def dense(position, normal, targetid, vertid, dpos, weight, dnormal=None):
    base = np.column_stack((position, normal)).astype(np.float64)
    targets = np.zeros((weight.shape[-1], *base.shape))
    for row, (target, vertex) in enumerate(zip(targetid, vertid, strict=True)):
        if not (0 <= target < len(targets) and 0 <= vertex < len(base)):
            continue
        delta = np.concatenate((dpos[row], np.zeros(3) if dnormal is None else dnormal[row]))
        if np.isfinite(delta).all():
            targets[target, vertex] += delta
    weights = weight.astype(np.float64)
    weights[~np.isfinite(weights)] = 0
    mixed = base + np.einsum('eit,tvc->eivc', weights, targets)
    points, normals = mixed[..., :3], mixed[..., 3:]
    bounds = np.zeros((*weight.shape[:2], 6))
    for env, instance in np.ndindex(weight.shape[:2]):
        for direction in normals[env, instance]:
            direction /= math.hypot(*direction) or 1
        if len(base):
            for axis, values in enumerate(points[env, instance].T):
                radius = (max(values) - min(values)) / 2
                bounds[env, instance, axis] = min(values) + radius
                bounds[env, instance, axis + 3] = radius
    return points, normals, bounds


def compare(actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype and actual.flags.c_contiguous
    limit = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    ratio = np.abs(actual - expected) / limit
    assert np.all(ratio <= 1), ratio.max()


def check(*args):
    expected = dense(*args)
    result = render_morph_targets(*args)
    for actual, reference in zip(result, expected, strict=True):
        compare(actual, reference, args[0].dtype)
    return result


def mesh(dtype):
    position = np.array([[1, 0, 0], [-2, 1, 3], [0, 0, -1], [0, 4, 2]], dtype)
    normal = np.array([[0, 0, 1], [0, 1, 0], [0, 0, 0], [1, 0, 0]], dtype)
    targetid = np.array([0, 1, 0, 2, 1, 0], np.int32)
    vertid = np.array([0, 0, 1, 2, 1, 0], np.int64)
    dpos = np.array([[2, 0, 0], [0, 1, 0], [0, 0, -2], [0, -3, 0], [1, 0, 0], [3, 0, 0]], dtype)
    dnormal = np.array([[1, 0, 0], [0, 2, 0], [0, -1, 0], [0, 0, 0], [0, 0, 1], [2, 0, 0]], dtype)
    return position, normal, targetid, vertid, dpos, dnormal


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_and_repeated_vertices(dtype, count):
    *inputs, dnormal = mesh(dtype)
    weights = np.random.default_rng(89).uniform(-1.5, 2, (count, 4, 3)).astype(dtype)
    weights[0] = [[1, 2, -1], [0, 0, 0], [1, 0, 1], [-1, 0.5, 0]]
    for array in (*inputs, weights, dnormal):
        array.flags.writeable = False
    result = check(*inputs, weights, dnormal)
    np.testing.assert_array_equal(result.position[0, 0, 0], [6, 2, 0])
    np.testing.assert_array_equal(result.normal[0, 2, 1], [0, 0, 0])
    np.testing.assert_array_equal(result.position[0, 1], inputs[0])
    np.testing.assert_array_equal(result.normal[0, 1], inputs[1])
    np.testing.assert_array_equal(result.position[:, :, 3], np.broadcast_to(inputs[0][3], (count, 4, 3)))


def test_frames_without_normal_deltas(dtype):
    *inputs, _ = mesh(dtype)
    weight = np.zeros((1, 1, 3), dtype)
    first = check(*inputs, weight)
    weight[0, 0] = [-2, 1, 2]
    second = check(*inputs, weight)
    np.testing.assert_array_equal(first.local_aabb[0, 0], [-0.5, 2, 1, 1.5, 2, 2])
    np.testing.assert_array_equal(second.local_aabb[0, 0], [-4.5, -1, 3, 4.5, 5, 4])
    np.testing.assert_array_equal(second.normal[0, 0], inputs[1])


def test_invalid_entries_are_local(dtype):
    position, normal, *_ = mesh(dtype)
    targets = np.array([-1, 3, 0, 1, 1, 0, 2, 1])
    vertices = np.array([0, 1, -1, 4, 2, 3, 0, 1])
    dpos = np.ones((8, 3), dtype)
    dnormal = np.ones_like(dpos)
    dpos[4, 1] = np.inf
    dnormal[5, 2] = np.nan
    weights = np.array([[[1, np.nan, -np.inf], [0, 2, 1], [1, np.inf, -1]]], dtype)
    with np.errstate(all='raise'):
        result = check(position, normal, targets, vertices, dpos, weights, dnormal)
    np.testing.assert_array_equal(result.position[0, 0], position)
    np.testing.assert_array_equal(result.normal[0, 0], normal)
    np.testing.assert_array_equal(result.position[0, 1, 1], [0, 3, 5])


@pytest.mark.parametrize(('vertices', 'targets', 'rows'), [(0, 3, 6), (4, 0, 6), (4, 3, 0)])
def test_empty_dimensions(dtype, vertices, targets, rows):
    position, normal, targetid, vertid, dpos, _ = mesh(dtype)
    weights = np.ones((2, 3, targets), dtype)
    result = check(position[:vertices], normal[:vertices], targetid[:rows], vertid[:rows], dpos[:rows], weights)
    np.testing.assert_array_equal(result.position, np.broadcast_to(position[:vertices], (2, 3, vertices, 3)))
    if not vertices:
        np.testing.assert_array_equal(result.local_aabb, 0)


def test_morph_before_skinning(dtype):
    *inputs, dnormal = mesh(dtype)
    weights = np.array([[[0, 1, 1], [0.5, -1, 2]]], dtype)
    points, normals, _ = dense(*inputs, weights, dnormal)
    result = check(*inputs, weights, dnormal)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype)
    shift = np.array([2, -3, 1], dtype)
    skinned = deform(shift[None, None], rotation[None, None], np.array([0]), np.eye(4, dtype=dtype)[None],
                     result.position[0, 1], result.normal[0, 1], np.zeros((4, 1), int), np.ones((4, 1), dtype))
    compare(skinned.position[0], points[0, 1] @ rotation.T + shift, dtype)
    compare(skinned.normal[0], normals[0, 1] @ rotation.T, dtype)


@pytest.mark.parametrize(('slot', 'bad', 'error'), [
    (0, np.full((4, 3), np.inf), ValueError), (1, np.zeros((3, 3)), ValueError),
    (2, np.zeros(6), ValueError), (3, np.zeros(5, int), ValueError),
    (4, np.zeros((6, 2)), ValueError), (5, np.zeros((2, 3)), ValueError),
    (6, np.zeros((5, 3)), ValueError), (6, np.zeros((6, 3), np.float32), TypeError),
])
def test_invalid_layout(slot, bad, error):
    *inputs, dnormal = mesh(np.float64)
    args = [*inputs, np.zeros((1, 2, 3)), dnormal]
    args[slot] = bad
    with pytest.raises(error):
        render_morph_targets(*args)


def _inputs(case):
    rng = np.random.default_rng(189)
    position, normal, target, vertex, delta, direction = mesh(np.float32)
    env = 129 if case == 'cross_batch' else 1 if case == 'shared' else 7
    weight = rng.uniform(-2, 2, (env, 3, 3)).astype(np.float32)
    weight[0] = [[1, 2, -1], [0, 0, 0], [1, 0, 1]]
    if case == 'reordered':
        order = np.array([2, 0, 1])
        target = np.argsort(order)[target]
        weight = weight[..., order]
    elif case == 'invalid':
        target = np.array([-1, 3, 0, 1, 1, 0, 0, 1, 2])
        vertex = np.array([0, 1, -1, 4, 2, 3, 0, 1, 2])
        delta = np.ones((len(target), 3), np.float32)
        direction = np.ones_like(delta)
        delta[4, 1], direction[5, 2] = np.inf, np.nan
        weight[1] = [[np.nan, 1, -np.inf], [2, np.inf, 1], [-1, np.nan, 2]]
        weight[2, 0] = np.nan
    elif case == 'frames':
        direction = None
    elif case == 'empty':
        position, normal = position[:0], normal[:0]
    elif case == 'no_targets':
        weight = weight[..., :0]
    elif case == 'random':
        position, normal = rng.normal(size=(2, 13, 3)).astype(np.float32)
        normal[-2:] *= np.array([[1e-41], [1e28]], np.float32)
        target = rng.integers(0, 3, 43)
        vertex = rng.integers(0, 11, 43)
        delta, direction = rng.normal(size=(2, 43, 3)).astype(np.float32)
    return position, normal, target, vertex, delta, weight, direction


def _check(actual, inputs, backend, case):
    from neuron_sim.render.export.render_morph_targets import kernel as morph

    expected = render_morph_targets(*inputs)
    assert actual._fields == expected._fields == morph.BINDING.writes
    for name in expected._fields:
        result, reference = getattr(actual, name), getattr(expected, name)
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        assert result.flags.c_contiguous
        np.testing.assert_array_equal(np.isfinite(result), np.isfinite(reference))
        assert np.isfinite(result).all()
        error = np.abs(result.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(reference.astype(np.float64)) + 1))
        assert np.all(ratio <= 1), (name, ratio.max())
    np.testing.assert_array_equal((actual.normal == 0).all(-1), (expected.normal == 0).all(-1))
    unchanged = (expected.position == inputs[0]).all(-1)
    np.testing.assert_array_equal((actual.position == inputs[0]).all(-1), unchanged)
    np.testing.assert_array_equal(actual.position[unchanged], expected.position[unchanged])
    if case == 'invalid':
        weight = inputs[5]
        np.testing.assert_array_equal(unchanged[..., :3], ~np.isfinite(weight) | (weight == 0))
        assert unchanged[..., 3].all()
    if case == 'empty':
        np.testing.assert_array_equal(actual.local_aabb, 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'trn2'])
@pytest.mark.parametrize('case', ['shared', 'reordered', 'invalid', 'cross_batch', 'frames', 'empty',
                                  'no_targets', 'random'])
def test_morph(case, backend, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_morph_targets import kernel as morph

    inputs = _inputs(case)
    spec, frame = morph.bind(*inputs)
    if case == 'invalid':
        assert spec.pairs == ((0, 0), (1, 1), (2, 2))
    group = 2 if case == 'reordered' else 1
    kernel = morph.build(spec, G=group)
    assert kernel is morph.build(spec, G=group)
    assert kernel.reads == ('weight',) and 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def compiled(*args):
        folder = tmp_path_factory.mktemp('morph')
        compile_trn2 = namespace()['compile_trn2']
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        return output

    weights = [frame.weight]
    if case == 'frames':
        weights.extend([np.zeros_like(frame.weight), -frame.weight])
    for weight in weights:
        current = frame.replace(weight=weight)
        if backend == 'trn2':
            actual = kernel.execute(current, compiled)
        elif group == 1:
            actual, info = _conv.run_segment(spec, current, morph.BINDING.segment)
            assert info['executed'] == 'simulator'
            assert info['instructions']['DMA'] == 5 * ((current.nenv + 127) // 128)
        else:
            actual = kernel.simulate(current)
        _check(actual, (*inputs[:5], weight, inputs[6]), backend, case)
