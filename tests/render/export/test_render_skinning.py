"""Check every external field on both the NKI and compiled trn2 paths."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.render.export.render_skinning.reference import deform
from neuron_sim.runtime import loader
from tests.support.chip_probe import resources
from tests.support.compiled import fresh


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    xpos = np.broadcast_to(np.array([[1, -2, 0], [0, 1, 2], [-1, 0, 1]], dtype), (count, 3, 3)).copy()
    xpos[:, 2, 1] = np.arange(count) / 64
    xmat = np.broadcast_to(np.eye(3, dtype=dtype), (count, 3, 3, 3)).copy()
    xmat[:, 0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    xmat[:, 2] = [[1, 0, 0], [0, 0.6, -0.8], [0, 0.8, 0.6]]
    xmat[1::2, 1] = xmat[0, 0].T
    bodyid = np.array([2, 0, 1, 2], np.int32)
    bind = np.broadcast_to(np.eye(4), (4, 4, 4)).copy()
    bind[0, :3, :3] = xmat[0, 0]
    bind[1, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    bind[:, :3, 3] = [[1, 2, 0], [0, 1, -1], [-1, 2, 1], [2, 0, 0]]
    position = np.array([[1, 2, 3], [-1, 0, 2], [0, 2, -1], [1, 0, 0], [4, -5, 2]], dtype)
    normal = np.array([[1, 0, 1], [0, -3, 0], [1, 2, 3], [0, 0, 0], [0, 0, 2]], dtype)
    jointid = np.array([[0, 1, 2, 3], [1, 1, 0, 2], [2, 3, 1, 0], [3, 0, 2, 1], [1, 2, 3, 0]], np.int32)
    weight = np.array([[2, 1, 3, 1], [1, 3, 2, 0], [0.25, 0.5, 0, 0], [8, 0, 0, 0], [0, 0, 0, 0]], dtype)
    return xpos, xmat, bodyid, np.linalg.inv(bind).astype(dtype), position, normal, jointid, weight


def reference(xpos, xmat, bodyid, inverse_bind, position, normal, jointid, weight):
    palette = np.empty((len(xpos), len(bodyid), 4, 4))
    points = np.empty((len(xpos), len(position), 3))
    directions = np.empty_like(points)
    bounds = np.zeros((len(xpos), 6))
    for env in range(len(xpos)):
        for joint, body in enumerate(bodyid):
            pose = np.eye(4)
            pose[:3, :3] = xmat[env, body]
            pose[:3, 3] = xpos[env, body]
            palette[env, joint] = pose @ inverse_bind[joint]
        for vertex, indices in enumerate(jointid):
            vectors = np.array([np.append(position[vertex], 1.), np.append(normal[vertex], 0.)]).T
            results, masses = [], []
            for joint, mass in zip(indices, weight[vertex], strict=True):
                if 0 <= joint < len(bodyid) and np.isfinite(mass) and mass > 0:
                    results.append(palette[env, joint] @ vectors)
                    masses.append(float(mass))
            mixed = np.average(results, axis=0, weights=masses) if results else vectors
            points[env, vertex] = mixed[:3, 0]
            direction = mixed[:3, 1]
            directions[env, vertex] = direction / (np.linalg.norm(direction) or 1)
        if len(position):
            for axis, values in enumerate(points[env].T):
                radius = (max(values) - min(values)) / 2
                bounds[env, axis] = min(values) + radius
                bounds[env, axis + 3] = radius
    return palette, points, directions, bounds


def compare(result, targets, dtype):
    for actual, expected in zip(result, targets, strict=True):
        assert actual.shape == expected.shape and actual.dtype == dtype
        assert actual.flags.c_contiguous
        limit = 16 * np.finfo(actual.dtype).eps * (np.abs(expected) + 1)
        ratio = np.abs(actual - expected) / limit
        assert np.all(ratio <= 1), ratio.max()


def reference_check(*args):
    result = deform(*args)
    compare(result, reference(*args), args[0].dtype)
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
def test_multibone_frames(dtype, count):
    args = scene(dtype, count)
    original = tuple(array.copy() for array in args)
    first = reference_check(*args)
    for array, before in zip(args, original, strict=True):
        np.testing.assert_array_equal(array, before)
    args[0][:, 0, 2] += 4
    args[1][:, 2] = np.eye(3)
    second = reference_check(*args)
    for old, new in zip(first, second, strict=True):
        assert not np.array_equal(old, new)
    np.testing.assert_array_equal(second.position[:, -1], np.tile(args[4][-1], (count, 1)))
    np.testing.assert_array_equal(second.normal[:, -1], np.tile([0, 0, 1], (count, 1)))


def test_bind_recovery(dtype):
    xpos, xmat, bodyid, inverse, position, normal, jointid, weight = scene(dtype)
    bind = np.linalg.inv(inverse)
    bodyid = np.arange(len(bind))
    result = reference_check(bind[None, :, :3, 3], bind[None, :, :3, :3], bodyid, inverse, position, normal, jointid,
                             weight)
    np.testing.assert_array_equal(result.palette, np.broadcast_to(np.eye(4), result.palette.shape))
    np.testing.assert_array_equal(result.position[0], position)


def test_invalid_influences(dtype):
    args = scene(dtype)
    jointid, weight = args[-2:]
    jointid[0] = [-1, 4, 999, 3]
    weight[1] = [np.nan, -1, np.inf, 2]
    weight[2] = [0, -np.inf, -1, np.nan]
    result = reference_check(*args)
    np.testing.assert_array_equal(result.position[0, 2], args[4][2])
    np.testing.assert_array_equal(result.normal[0, 3], 0)


def test_opposed_rotations(dtype):
    xpos, xmat, bodyid, inverse, position, normal, jointid, weight = scene(dtype)
    inverse[:] = np.eye(4)
    xmat[0, 2] = np.diag([-1, -1, 1])
    jointid[1] = [0, 2, 0, 2]
    weight[1] = [1, 2, 1, 0]
    result = reference_check(xpos, xmat, bodyid, inverse, position, normal, jointid, weight)
    np.testing.assert_array_equal(result.normal[0, 1], 0)
    np.testing.assert_array_equal(result.position[0, 1], [-0.5, 0.5, 3.5])


@pytest.mark.parametrize('empty', ['mesh', 'slots', 'joints'])
def test_empty_tables(dtype, empty):
    args = list(scene(dtype, 7))
    if empty == 'mesh':
        args[4:] = [array[:0] for array in args[4:]]
    elif empty == 'slots':
        args[6:] = [array[:, :0] for array in args[6:]]
    else:
        args[2:4] = [array[:0] for array in args[2:4]]
    result = reference_check(*args)
    if empty == 'mesh':
        np.testing.assert_array_equal(result.world_aabb, 0)
    else:
        np.testing.assert_array_equal(result.position, np.broadcast_to(args[4], result.position.shape))


@pytest.mark.parametrize('factor', ['tiny', 'max'])
def test_weight_scale(dtype, factor):
    args = scene(dtype)
    args[-1][:] = 1
    expected = reference(*args)
    args[-1][:] = getattr(np.finfo(dtype), factor)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        actual = deform(*args)
    compare(actual, expected, dtype)


@pytest.mark.parametrize('field', ['bodyid', 'inverse_bind', 'jointid', 'weight', 'normal'])
def test_invalid_tables(dtype, field):
    args = list(scene(dtype))
    if field == 'bodyid':
        args[2][0] = -1
    elif field == 'inverse_bind':
        args[3][0, 3, 0] = 1
    elif field == 'jointid':
        args[6] = args[6].astype(dtype)
    elif field == 'weight':
        args[7] = args[7][:, :-1]
    else:
        args[5] = args[5].astype(np.float16)
    with pytest.raises(TypeError if field == 'normal' else ValueError):
        deform(*args)


CASES = [
    ('frames', 1), ('frames', 7), ('frames', 129), ('permutation', 129), ('invalid', 7),
    ('cancel', 7), ('zero', 1), ('tiny', 7), ('max', 7), ('empty_mesh', 1), ('empty_joints', 7),
    ('empty_slots', 7), ('singleton', 1), ('bind', 7), ('group', 129), ('random', 129),
]


@pytest.fixture(scope='module')
def model():
    source = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body/><body/></worldbody></mujoco>')
    return loader.put_model(source).cast(np.float32)


@pytest.fixture(scope='module')
def compiler():
    return fresh().compile_trn2


def inputs(model, case, count):
    from neuron_sim.render.export.render_skinning import kernel as render_skinning

    xpos, xmat, bodies, bind, points, normals, ids, weights = scene(np.float32, count)
    if case == 'invalid':
        ids[0] = [-1, 4, 999, 3]
        weights[1] = [np.nan, -1, np.inf, 2]
        weights[2] = [0, -np.inf, -1, np.nan]
    elif case == 'cancel':
        bind[:] = np.eye(4)
        xmat[:, 2] = np.eye(3)
        xmat[:, 0] = np.diag([-1, -1, 1])
        normals[0] = [1, 2, 0]
        weights[0] = [1, 1, 0, 0]
    elif case == 'zero':
        weights.fill(0)
    elif case in ('tiny', 'max'):
        weights.fill(getattr(np.finfo(np.float32), case))
    elif case == 'empty_mesh':
        points, normals, ids, weights = points[:0], normals[:0], ids[:0], weights[:0]
    elif case == 'empty_joints':
        bodies, bind = bodies[:0], bind[:0]
    elif case == 'empty_slots':
        ids, weights = ids[:, :0], weights[:, :0]
    elif case == 'singleton':
        points, normals, ids, weights = points[:1], normals[:1], ids[:1, :1], weights[:1, :1]
    elif case == 'bind':
        bodies = np.arange(3, dtype=np.int32)
        bind = bind[:3]
        current = np.linalg.inv(bind)
        xpos[:], xmat[:] = current[:, :3, 3], current[:, :3, :3]
    elif case == 'permutation':
        order = np.random.default_rng(156).permutation(count)
        xpos, xmat = xpos[order], xmat[order]
    elif case in ('random', 'group'):
        rng = np.random.default_rng(count)
        xpos[:] = rng.normal(size=xpos.shape)
        xmat[:] = np.linalg.qr(rng.normal(size=xmat.shape))[0]
        bind[:, :3, :3] = np.linalg.qr(rng.normal(size=(4, 3, 3)))[0]
        weights[:] = rng.uniform(size=weights.shape)
        normals[1] *= 1.e-30
        normals[2] *= 1.e30
    mesh = render_skinning.Mesh(bodies, bind, points, normals, ids, weights)
    data = loader.make_data(model, count, np.float32).replace(xpos=xpos, xmat=xmat)
    return mesh, data


def compiled(kernel, data, compiler, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_skinning import kernel as render_skinning

    batch = 128 * kernel.G
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        directory = folder / str(index)
        directory.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler(kernel.function, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        report = resources(directory)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        assert report['instructions']['DMA'] == kernel.instructions['DMA']
        shapes = ((max(kernel.joints, 1), 16), (max(kernel.vertices, 1), 3), (max(kernel.vertices, 1), 3), (1, 6))
        for output, shape in zip(outputs, shapes, strict=True):
            assert output.shape == (128, kernel.G, *shape) and output.dtype == np.float32
        chunks.append(tuple(output.reshape(batch, *output.shape[2:]) for output in outputs))
    fields = []
    for parts in zip(*chunks, strict=True):
        values = np.concatenate(parts)
        padding = values[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(values[0], padding.shape))
        fields.append(values[:data.nenv])
    palette, points, normals, box = fields
    return render_skinning.RenderSkinning(palette[:, :kernel.joints].reshape(data.nenv, kernel.joints, 4, 4),
                                          points[:, :kernel.vertices], normals[:, :kernel.vertices], box[:, 0])


def kernel_check(frame, expected):
    assert frame._fields == expected._fields
    for name, actual, reference in zip(frame._fields, frame, expected, strict=True):
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        delta = np.abs(actual.astype(np.float64) - reference)
        limit = 16 * np.finfo(np.float32).eps * (np.abs(reference.astype(np.float64)) + 1)
        ratio = (delta / limit).max(initial=0)
        assert ratio <= 1, (name, ratio)
    np.testing.assert_array_equal(frame.palette[:, :, 3], expected.palette[:, :, 3])


def exercise(model, case, count, run):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_skinning import kernel as render_skinning

    mesh, data = inputs(model, case, count)
    kernel = render_skinning.build(model, G=2 if case == 'group' else 1, mesh=mesh)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    frame = run(kernel, data, 0)
    expected = deform(data.xpos, data.xmat, *mesh)
    kernel_check(frame, expected)
    active = ((mesh.jointid >= 0) & (mesh.jointid < len(mesh.bodyid))
              & np.isfinite(mesh.weight) & (mesh.weight > 0)).any(axis=1)
    rest = np.broadcast_to(mesh.position, frame.position.shape)
    np.testing.assert_array_equal(frame.position[:, ~active], rest[:, ~active])
    if case == 'frames':
        if count > 1:
            assert not np.array_equal(frame.position[0, 0], frame.position[-1, 0])
        xpos, xmat = data.xpos.copy(), data.xmat.copy()
        xpos[:, 0, 2] += 4
        xmat[:, 2] = np.eye(3)
        second = run(kernel, data.replace(xpos=xpos, xmat=xmat), 1)
        kernel_check(second, deform(xpos, xmat, *mesh))
        for old, new in zip(frame, second, strict=True):
            assert not np.array_equal(old, new)
        np.testing.assert_array_equal(frame.position[:, -1], np.broadcast_to(mesh.position[-1], (count, 3)))
    elif case == 'cancel':
        np.testing.assert_array_equal(frame.normal[:, 0], 0)
    elif case == 'bind':
        np.testing.assert_array_equal(frame.palette, np.broadcast_to(np.eye(4), frame.palette.shape))
        np.testing.assert_array_equal(expected.position, rest)
    elif case == 'empty_mesh':
        np.testing.assert_array_equal(frame.world_aabb, 0)
    elif case == 'singleton':
        np.testing.assert_array_equal(frame.world_aabb[:, 3:], 0)


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count'), CASES)
def test_level1(model, case, count):
    exercise(model, case, count, lambda kernel, data, index: kernel.simulate(data))


@pytest.mark.compiled
@pytest.mark.parametrize(('case', 'count'), CASES)
def test_level2(model, compiler, tmp_path, case, count):
    exercise(model, case, count, lambda kernel, data, index: compiled(kernel, data, compiler, tmp_path / str(index)))


@pytest.mark.simulator
def test_level1_bad_indices(model):
    from neuron_sim.render.export.render_skinning import kernel as render_skinning

    mesh, data = inputs(model, 'frames', 7)
    reference = deform(data.xpos, data.xmat, *mesh)
    mesh.jointid[0, 0] = 1
    wrong = render_skinning.build(model, mesh=mesh).simulate(data)
    with pytest.raises(AssertionError, match='position'):
        kernel_check(wrong, reference)
    mesh.bodyid[0] = model.nbody
    with pytest.raises(ValueError, match='bodyid'):
        render_skinning.build(model, mesh=mesh)


@pytest.mark.simulator
def test_level1_dispatch(model):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_skinning import kernel as render_skinning

    mesh, data = inputs(model, 'frames', 129)
    bound = replace(model, arrays={**model.arrays, **mesh._asdict()})
    frame, info = _conv.run_segment(bound, data, 'render_skinning')
    assert info['executed'] == 'simulator'
    assert info['instructions']['DMA'] == 2 * render_skinning.build(bound).instructions['DMA']
    kernel_check(frame, deform(data.xpos, data.xmat, *mesh))
