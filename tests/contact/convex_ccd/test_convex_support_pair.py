"""Replay both support queries from the pre-query geometry, never from winner IDs."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.convex_support_pair import support_pair
from neuron_sim.primitives.vector_math.reference import make_frame
from tests.support import compiled
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _enumerate(vert, pos, mat, direction):
    points, scores = [], []
    for vertex in vert:
        offset = np.empty(3)
        mujoco.mju_mulMatVec3(offset, mat.astype(float).ravel(), vertex.astype(float))
        scores.append(mujoco.mju_dot3(offset, direction.astype(float)))
        points.append(pos.astype(float) + offset)
    return np.array(points), np.array(scores)


def _check(point, index, shape, direction, dtype):
    points, scores = _enumerate(*shape, direction)
    assert index.dtype.kind in 'iu' and 0 <= index < len(scores)
    if dtype == np.float64:
        assert index == scores.argmax()
    else:
        band = 16 * np.finfo(np.float32).eps * abs(scores.max())
        assert scores[index] >= scores.max() - band
    assert_fields({'contact_pos': point}, {'contact_pos': points[index]}, 'narrowphase_mesh_mesh', dtype=dtype)


def test_rotated_mixed_batch_and_swap(dtype):
    verts = np.array([[2, 0, 0], [-1, 1, 0], [-1, -2, 0], [0, 0, 3]], dtype=dtype)
    other = np.concatenate((verts, [[0, 0, -3]])).astype(dtype)
    rotations = np.stack([np.roll(np.eye(3, dtype=dtype), shift, axis=0) for shift in range(3)])
    positions = np.array([[.25, -.5, 1], [2, 0, 1], [-1, 2, .75]], dtype=dtype)
    directions = np.array([[[1, .2, -.4]], [[-.3, .8, 1]]], dtype=dtype)
    first = verts, positions, rotations
    second = other, -positions, rotations[::-1]
    pa, pb, ia, ib = support_pair(*first, *second, directions)
    assert ia.shape == ib.shape == (2, 3)
    assert pa.shape == pb.shape == (2, 3, 3)
    for row, env in np.ndindex(ia.shape):
        _check(pa[row, env], ia[row, env], (verts, positions[env], rotations[env]), directions[row, 0], dtype)
        _check(pb[row, env], ib[row, env], (other, -positions[env], rotations[::-1][env]), -directions[row, 0], dtype)
    assert np.unique(ia[0]).size > 1 and np.unique(ib[0]).size > 1
    for observed, expected in zip(support_pair(*second, *first, -directions), (pb, pa, ib, ia), strict=True):
        np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize('slope', [0, 2**-26])
def test_complete_tied_witness(dtype, slope):
    vert = np.array([[1, -1, 0], [-1, 1, 0], [1, 1, 1], [-1, -1, 1]], dtype=dtype)
    shape = vert, np.zeros(3, dtype), np.eye(3, dtype=dtype)
    direction = np.array([1, slope, 0], dtype=dtype)
    pa, pb, ia, ib = support_pair(*shape, *shape, direction)
    _check(pa, ia, shape, direction, dtype)
    _check(pb, ib, shape, -direction, dtype)


def test_separated_single_contact(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <mesh name="tet" vertex="1 0 0  -1 1 0  -1 -1 0  0 0 2"/></asset><worldbody>
      <geom name="a" type="mesh" mesh="tet"/><body><freejoint/>
      <geom name="b" type="mesh" mesh="tet"/></body></worldbody>
      <contact><pair geom1="a" geom2="b" margin="0.25"/></contact></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    verts = model.mesh_vert.astype(dtype)
    mat_a = np.eye(3, dtype=dtype)
    mat_b = np.roll(mat_a, 1, axis=0)
    pos_a = np.array([.25, -.75, .5], dtype=dtype)
    direction = np.array([2, -3, 4], dtype=dtype)
    points_a, scores_a = _enumerate(verts, pos_a, mat_a, direction)
    points_b, scores_b = _enumerate(verts, np.zeros_like(pos_a), mat_b, -direction)
    assert all(np.count_nonzero(scores == scores.max()) == 1 for scores in (scores_a, scores_b))
    pos_b = (points_a[scores_a.argmax()] - points_b[scores_b.argmax()] + direction / 32).astype(dtype)
    data.geom_xpos[:] = [pos_a, pos_b]
    data.geom_xmat[:] = [mat_a.ravel(), mat_b.ravel()]
    mujoco.mj_collision(model, data)
    assert data.ncon == 1
    contact = data.contact[0]
    assert tuple(contact.geom) == (0, 1) and contact.dist > 0
    pa, pb, ia, ib = support_pair(verts, pos_a, mat_a, verts, pos_b, mat_b, direction)
    gap = pb - pa
    got = dict(contact_dist=np.linalg.norm(gap), contact_frame=make_frame(gap), contact_pos=(pa + pb) / 2)
    want = dict(contact_dist=contact.dist, contact_frame=contact.frame.reshape(3, 3), contact_pos=contact.pos)
    assert_fields(got, want, 'narrowphase_mesh_mesh', dtype=dtype)
    assert (ia, ib) == (scores_a.argmax(), scores_b.argmax())


FIELDS = ('vert_a', 'pos_a', 'mat_a', 'vert_b', 'pos_b', 'mat_b', 'direction')


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    env = np.arange(129)
    case = env % 8
    vertices_a = [[2, -1, 0], [-1, 1, 0], [2, 1, 1], [-1, -2, 1]]
    vertices_b = [[1, 1, 0], [-2, -1, 0], [.5, -.5, 3], [1, -2, -1], [-2, 2, .5]]
    scale = 1 + (env // 8)[:, None, None] * .017
    vert_a, vert_b = vertices_a * scale, vertices_b / scale
    vert_a[case == 5, 2, 0] += 2**-26
    pos_a = np.tile([-.7, .2, .3], (len(env), 1))
    pos_b = np.tile([9.1, -2.4, .8], (len(env), 1))
    pos_a[case == 2] += [.5, 1.25, -.75]
    pos_b[case == 3] += [-.25, .75, 2.5]
    mat_a = np.tile(np.eye(3), (len(env), 1, 1))
    mat_b = mat_a.copy()
    mat_a[case == 7] = np.roll(np.eye(3), 1, axis=0)
    mat_b[case == 7] = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
    direction = np.tile([.8, -.3, 1.], (len(env), 1))
    direction[case == 1] *= -1
    direction[(case == 4) | (case == 5)] = [1, 0, 0]
    direction[case == 6] = 0
    path = tmp_path_factory.mktemp('support') / 'queries.npz'
    np.savez(path, vert_a=vert_a, pos_a=pos_a, mat_a=mat_a, vert_b=vert_b, pos_b=pos_b, mat_b=mat_b,
             direction=direction)
    return path


def _load(path, count, dtype):
    with np.load(path, allow_pickle=False) as record:
        assert set(record.files) == set(FIELDS)
        return tuple(record[name][:count].astype(dtype) for name in FIELDS)


def _run(inputs, backend, folder):
    import nki

    from neuron_sim.contact.convex_ccd import separated_support_pair as device
    from tests.support import kernel_contract_checks as _testing

    count = len(inputs[-1])
    group = (count + 127) // 128
    kernel = device.build(group, vertices_a=inputs[0].shape[1], vertices_b=inputs[3].shape[1])
    rows = np.arange(128 * group) % count
    args = [field[rows].reshape(shape) for field, shape in zip(inputs, kernel.shapes, strict=True)]
    if backend == 'bir':
        compiler = compiled.fresh()
        neff, tiles = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        assert backend == 'nki'
        with _testing.simulator_only():
            tiles = nki.simulate(kernel.function)(*args)
    outputs = []
    for tile, width in zip(tiles, (3, 3, 1, 1), strict=True):
        assert tile.shape == (128, group, 1, width)
        assert tile.dtype == (np.float32 if width == 3 else np.int32)
        outputs.append(tile.reshape(-1, width)[:count] if width == 3 else tile.ravel()[:count])
    return outputs


def test_double_replay(packet):
    from tests.contact.convex_ccd.test_separated_support_pair import _check_pair

    inputs = _load(packet, 129, np.float64)
    _check_pair(inputs, support_pair(*inputs), np.float64)


def test_unique_and_rounded_extrema(packet):
    for dtype in (np.float64, np.float32):
        vert_a, pos_a, mat_a, vert_b, pos_b, mat_b, direction = _load(packet, 7, dtype)
        for vertices, positions, matrices, sign in ((vert_a, pos_a, mat_a, 1), (vert_b, pos_b, mat_b, -1)):
            winners = []
            for row in (0, 1):
                _, scores = _enumerate(vertices[row], positions[row], matrices[row], sign * direction[row])
                best, runner_up = np.sort(scores)[-2:][::-1]
                assert best - runner_up > 16 * np.finfo(np.float32).eps * abs(best)
                winners.append(scores.argmax())
            assert winners[0] != winners[1]
        _, scores = _enumerate(vert_a[5], pos_a[5], mat_a[5], direction[5])
        assert np.count_nonzero(scores == scores.max()) == (2 if dtype == np.float32 else 1)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('backend', ['nki', pytest.param('bir', marks=pytest.mark.compiled)])
def test_kernel_replay(packet, count, backend, tmp_path):
    from tests.contact.convex_ccd.test_separated_support_pair import _check_pair
    from tests.support import kernel_contract_checks as _testing

    inputs = _load(packet, count, np.float32)
    actual = _run(inputs, backend, tmp_path)
    numpy_ref = support_pair(*inputs)
    for result in (actual, numpy_ref):
        _check_pair(inputs, result, np.float32)
    for point, index, ref_point, ref_index in zip(actual[:2], actual[2:], numpy_ref[:2], numpy_ref[2:], strict=True):
        same = index == ref_index
        _testing.assert_kernel_fields('narrowphase_mesh_mesh', '*', {'contact_pos': point[same]},
                                      {'contact_pos': ref_point[same]})
