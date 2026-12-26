"""Independent affine solves and closed-form checks for mesh tangent frames.

Live mesh inputs, closed-form seams and float32 reference checks on NKI; trn2 compilation and instruction simulation
for live tangent-frame batches.
"""

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.export.mesh_tangent_frame.reference import mesh_tangent_frame
from neuron_sim.render.export.mesh_tangent_frame.reference import mesh_tangent_frame as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def fan(dtype, count=1):
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -3, 0]], dtype)
    position = np.tile(points, (count, 1, 1))
    normal = np.zeros_like(position)
    normal[..., 2] = 3
    tri = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]], np.int32)
    uv = np.tile(np.array([[0, 0], [1, 0], [0, 1]], dtype), (4, 1, 1))
    uv[2, 2, 1] = -1
    owner = tri.astype(np.int64)
    owner[3] += 10**10
    return dict(position=position, normal=normal, tri=tri, uv=uv, owner=owner)


def reference(position, normal, tri, uv, owner):
    shape = (len(position),) + tri.shape
    tangent = np.zeros(shape + (3,))
    sign = np.zeros(shape)
    coords = np.broadcast_to(uv, shape + (2,))
    for env, vertices in enumerate(position.astype(float)):
        groups = defaultdict(list)
        for face, indices in enumerate(tri):
            affine = np.column_stack((coords[env, face], np.ones(3)))
            points = vertices[indices]
            if not np.isfinite(affine).all() or not np.isfinite(points).all() or np.linalg.det(affine) == 0:
                continue
            derivative = np.linalg.solve(affine, points)[:2]
            for corner, vertex in enumerate(indices):
                axis = normal[env, vertex].astype(float)
                if not np.isfinite(axis).all() or not axis.any():
                    continue
                axis /= np.linalg.norm(axis)
                orientation = np.linalg.det(np.vstack((derivative, axis)))
                if orientation:
                    key = owner[face, corner], np.sign(orientation)
                    groups[key].append(((env, face, corner), axis, derivative))
        for members in groups.values():
            total = sum(item[2] for item in members)
            for index, axis, _ in members:
                projected = (np.eye(3) - np.outer(axis, axis)) @ total.T
                orientation = np.linalg.det(np.column_stack((projected, axis)))
                if orientation:
                    tangent[index] = projected[:, 0] / np.linalg.norm(projected[:, 0])
                    sign[index] = np.sign(orientation)
    return tangent, sign, sign != 0


def close(actual, expected):
    error = np.abs(actual.astype(float) - expected) / (np.abs(expected) + 1)
    assert error.max(initial=0) <= 16 * np.finfo(actual.dtype).eps


def reference_check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    with np.errstate(all='raise'):
        result = mesh_tangent_frame(**inputs)
    for field, value in inputs.items():
        np.testing.assert_array_equal(value, before[field], strict=True)
    tangent, sign, valid = reference(**inputs)
    dtype = inputs['position'].dtype
    assert result.tangent.dtype == result.handedness.dtype == dtype
    assert result.tangent.shape == tangent.shape
    np.testing.assert_array_equal(result.valid, valid, strict=True)
    np.testing.assert_array_equal(result.handedness, sign.astype(dtype), strict=True)
    np.testing.assert_array_equal(result.tangent[~valid], 0)
    close(result.tangent, tangent)
    axis = inputs['normal'][:, inputs['tri']][valid]
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    direction = result.tangent[valid]
    bitangent = result.handedness[valid, None] * np.cross(axis, direction)
    basis = np.stack((direction, bitangent, axis), axis=-1)
    close(basis.swapaxes(-1, -2) @ basis, np.eye(3))
    return result


def test_shared_and_split_seams(dtype):
    result = reference_check(fan(dtype))
    expected = np.array([[2, 1, 0], [2, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    close(result.tangent[0, :, 0], expected / np.linalg.norm(expected, axis=1, keepdims=True))
    np.testing.assert_array_equal(result.handedness[0, :, 0], [1, 1, -1, 1])


@pytest.mark.parametrize('component', [0, 1])
@pytest.mark.parametrize('reverse', [False, True])
def test_mirror_winding(dtype, component, reverse):
    inputs = fan(dtype)
    inputs['uv'][..., component] *= -1
    if reverse:
        for field in ('tri', 'owner', 'uv'):
            inputs[field] = inputs[field][:, ::-1]
    result = reference_check(inputs)
    np.testing.assert_array_equal(result.handedness[0, :, 1], [-1, -1, 1, -1])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_deformation(dtype, count):
    inputs = fan(dtype, count)
    rng = np.random.default_rng(39)
    inputs['uv'] = np.tile(inputs['uv'], (count, 1, 1, 1))
    inputs['uv'] += rng.uniform(-0.08, 0.08, inputs['uv'].shape).astype(dtype)
    inputs['normal'][::3] *= -1
    inputs['normal'] += rng.uniform(-0.4, 0.4, inputs['normal'].shape).astype(dtype)
    initial = reference_check(inputs)
    inputs['position'] += rng.uniform(-0.2, 0.2, inputs['position'].shape).astype(dtype)
    changed = reference_check(inputs)
    assert np.all(np.any(initial.tangent != changed.tangent, axis=(1, 2, 3)))


@pytest.mark.parametrize('fault', ['flat', 'collapsed', 'line_uv', 'constant_uv', 'nan_uv', 'inf_position'])
def test_bad_face_isolated(dtype, fault):
    inputs = fan(dtype)
    if fault == 'flat':
        inputs['position'][0, 1] = [0, 2, 0]
    elif fault == 'collapsed':
        inputs['tri'][0, 1] = 0
    elif fault == 'line_uv':
        inputs['uv'][0, 2] = [2, 0]
    elif fault == 'constant_uv':
        inputs['uv'][0] = 2
    elif fault == 'nan_uv':
        inputs['uv'][0, 0] = np.nan
    else:
        inputs['position'][0, 1] = np.inf
    result = reference_check(inputs)
    assert not result.valid[0, 0].any()
    assert result.valid[0, 1].all()
    np.testing.assert_array_equal(result.tangent[0, 1, 0], [0, 1, 0])


@pytest.mark.parametrize('bad', [[0, 0, 0], [1, 0, 0], [0, np.nan, 1]])
def test_unusable_normal(dtype, bad):
    inputs = fan(dtype)
    inputs['normal'][0, 0] = bad
    result = reference_check(inputs)
    assert not result.valid[..., 0].any()
    assert result.valid[..., 1:].all()


def test_cancelled_sum(dtype):
    inputs = fan(dtype)
    inputs['uv'][1] = [[0, 0], [0, -1], [0.5, 0]]
    result = reference_check(inputs)
    assert not result.valid[0, :2, 0].any()


def test_duplicate_vertex_shared_owner(dtype):
    inputs = fan(dtype)
    for field in ('position', 'normal'):
        inputs[field] = np.concatenate((inputs[field], inputs[field][:, :1]), axis=1)
    inputs['tri'][1, 0] = 5
    inputs['normal'][0, 5] = [1, 0, 2]
    result = reference_check(inputs)
    close(result.tangent[0, 0, 0], np.array([2, 1, 0]) / np.sqrt(5))
    assert result.tangent[0, 1, 0, 2] < 0


@pytest.mark.parametrize('exponent', [-80, 80])
def test_uniform_scale(dtype, exponent):
    inputs = fan(dtype)
    inputs['position'] *= dtype(2.0**exponent)
    inputs['uv'] *= dtype(2.0**exponent)
    assert reference_check(inputs).valid.all()


def test_empty(dtype):
    inputs = fan(dtype)
    reference_check({name: value[:, :0] if name in ('position', 'normal') else value[:0] for name, value in inputs.items()})


@pytest.mark.parametrize('field', ['tri', 'owner', 'uv', 'normal'])
def test_invalid_inputs(field):
    inputs = fan(np.float32)
    if field in ('tri', 'owner'):
        inputs[field][0, 0] = -1
    elif field == 'uv':
        inputs[field] = inputs[field].astype(np.float64)
    else:
        inputs[field] = inputs[field][..., :2]
    with pytest.raises((ValueError, TypeError)):
        mesh_tangent_frame(**inputs)


CASES = ('seam', 'move', 'rotate_uv', 'mirror_u', 'mirror_v', 'reverse_normal', 'tilt', 'zero_normal',
         'flat', 'line_uv', 'constant_uv', 'cancel', 'nan_uv', 'inf_vertex', 'nan_normal', 'tiny', 'large',
         'uv_at_eps', 'uv_above_eps', 'area_at_eps', 'area_above_eps')


def mixed_mesh(count):
    data = fan(np.float32, count)
    position, normal = data['position'], data['normal']
    uv = data['uv'] = np.tile(data['uv'], (count, 1, 1, 1))
    position[1, 1] = [2, 1, 0]
    uv[2, 0] = [[0, 0], [0, -1], [1, 0]]
    uv[3, ..., 0] *= -1
    uv[4, ..., 1] *= -1
    normal[5, 0] *= -1
    normal[6, 0] = [2, -1, 3]
    normal[7, 0] = 0
    position[8, 1] = [0, 2, 0]
    uv[9, 0, 2] = [2, 0]
    uv[10, 0] = 2
    uv[11, 1] = [[0, 0], [0, -1], [0.5, 0]]
    uv[12, 0, 0] = np.nan
    position[13, 1] = np.inf
    normal[14, 0, 1] = np.nan
    for index, exponent in ((15, -80), (16, 80)):
        position[index] *= np.float32(2.**exponent)
        uv[index] *= np.float32(2.**exponent)
    for offset, height in enumerate((np.finfo(np.float32).eps, 2 * np.finfo(np.float32).eps)):
        uv[17 + offset, 0, 2] = [1, height]
        position[19 + offset, 2] = [1, height, 0]
    rng = np.random.default_rng(139)
    for field, radius in ((position, .2), (normal, .4), (uv, .08)):
        live = field[len(CASES):]
        live += rng.uniform(-radius, radius, live.shape).astype(np.float32)
    normal[len(CASES)::3] *= -1
    position[-1, 1] = [1, 2, -1]
    return data


def check(result, expected):
    for actual, want in zip(result, expected, strict=True):
        assert actual.shape == want.shape and actual.dtype == want.dtype
    np.testing.assert_array_equal(result.valid, expected.valid)
    np.testing.assert_array_equal(result.handedness, expected.handedness)
    np.testing.assert_array_equal(result.tangent[~expected.valid], 0.)
    error = np.abs(result.tangent.astype(float) - expected.tangent)
    ratio = error / ((1 + np.abs(expected.tangent.astype(float))) * (16 * np.finfo(np.float32).eps))
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert np.all(ratio <= 1), (worst, result.tangent[worst], expected.tangent[worst])


def simulate(data, **options):
    from neuron_sim.render.export.mesh_tangent_frame import kernel
    from tests.support.kernel_contract_checks import simulator_only
    with simulator_only():
        result = kernel.mesh_tangent_frame(**data, **options)
    check(result, numpy_ref(**data))
    return result


def check_case(frames, case):
    from neuron_sim.render.export.mesh_tangent_frame import kernel
    index = CASES.index(case)
    result, expected = (kernel.MeshTangentFrame(*(field[index] for field in frame)) for frame in frames)
    check(result, expected)
    if case in ('zero_normal', 'nan_normal'):
        assert not result.valid[:, 0].any() and result.valid[:, 1:].all()
    if case in ('flat', 'line_uv', 'constant_uv', 'nan_uv', 'inf_vertex', 'uv_at_eps'):
        assert not result.valid[0].any() and result.valid[1].all()
    if case == 'area_at_eps':
        assert not result.valid[:2].any() and result.valid[2:].all()
    if case in ('uv_above_eps', 'area_above_eps'):
        assert result.valid[0].all()
    if case == 'cancel':
        assert not result.valid[:2, 0].any()


@pytest.fixture(scope='module')
def mixed():
    from neuron_sim.render.export.mesh_tangent_frame import kernel
    from tests.support.kernel_contract_checks import simulator_only
    data = mixed_mesh(129)
    with simulator_only():
        result = kernel.mesh_tangent_frame(**data)
    return result, numpy_ref(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_corner_paths(mixed, case):
    check_case(mixed, case)


@pytest.mark.simulator
def test_deformed_and_tail(mixed):
    check(*mixed)


@pytest.mark.simulator
def test_reverse_winding():
    data = fan(np.float32)
    for name in ('tri', 'owner', 'uv'):
        data[name] = data[name][:, ::-1]
    result = simulate(data)
    np.testing.assert_array_equal(result.handedness[0, :, 2], [1, 1, -1, 1])


@pytest.mark.simulator
def test_seam_and_regroup():
    data = fan(np.float32)
    initial = simulate(data)
    expected = np.array([[2, 1, 0], [2, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert np.all(np.abs(initial.tangent[0, :, 0] - expected) <= 16 * np.finfo(np.float32).eps)
    np.testing.assert_array_equal(initial.handedness[0, :, 0], [1, 1, -1, 1])
    data['owner'][3, 0] = 0
    shared = simulate(data)
    assert shared.tangent[0, 0, 0, 1] < 0
    data['owner'][1, 0] = 10**12
    split = simulate(data)
    np.testing.assert_array_equal(split.tangent[0, 1, 0], [0, 1, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('count,group', [(1, 1), (7, 2), (129, 1)])
def test_live_geometry(count, group):
    data = fan(np.float32, count)
    before = simulate(data, G=group)
    data['position'][-1, 1] += [0, 1, 1]
    after = simulate(data, G=group)
    np.testing.assert_array_equal(before.tangent[:-1], after.tangent[:-1])
    assert after.tangent[-1, 0, 1, 1] > 0 and before.tangent[-1, 0, 1, 1] == 0
    data['uv'][0, 2, 1] *= -1
    flipped = simulate(data, G=group)
    np.testing.assert_array_equal(flipped.handedness[:, 0, 1], -after.handedness[:, 0, 1])


@pytest.mark.simulator
def test_split_normals_and_repeated_corner():
    data = fan(np.float32, 7)
    for name in ('position', 'normal'):
        data[name] = np.concatenate((data[name], data[name][:, :1]), axis=1)
    data['tri'][1, 0] = 5
    data['normal'][:, 5] = [1, 0, 2]
    data['tri'][3, 1] = 0
    result = simulate(data)
    assert (result.tangent[:, 1, 0, 2] < 0).all()
    assert not result.valid[:, 3].any()


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['normal', 'uv', 'tri', 'owner'])
def test_invalid_input(field):
    from neuron_sim.render.export.mesh_tangent_frame import kernel
    data = fan(np.float32)
    if field in ('tri', 'owner'):
        data[field][0, 0] = -1
    else:
        data[field] = data[field].astype(float)
    with pytest.raises((TypeError, ValueError)):
        kernel.mesh_tangent_frame(**data)


def compiled(data, tmp_path_factory):
    from neuron_sim.render.export.mesh_tangent_frame import kernel
    count, nvertex = data['position'].shape[:2]
    tri = data['tri']
    program = kernel.build(nvertex=nvertex, tri=tri, owner=data['owner'])
    batch = SimpleNamespace(nenv=count, **data)
    batch.uv = np.broadcast_to(data['uv'], (count, *tri.shape, 2))
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    blocks = []
    for args in program.batches(batch):
        folder = tmp_path_factory.mktemp('tangent')
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        for field, width in zip(outputs, (3, 1, 1), strict=True):
            assert field.shape == (128, 1, tri.size, width) and field.dtype == np.float32
        assert np.isin(outputs[2], [0., 1.]).all()
        blocks.append(outputs)
    assert len(blocks) == (count + 127) // 128
    tangent, sign, valid = (np.concatenate(parts)[:count] for parts in zip(*blocks, strict=True))
    shape = (count, *tri.shape)
    return kernel.MeshTangentFrame(tangent.reshape(*shape, 3), sign.reshape(shape), valid.reshape(shape).astype(bool))


@pytest.fixture(scope='module')
def frames(tmp_path_factory):
    data = mixed_mesh(129)
    return compiled(data, tmp_path_factory), numpy_ref(**data)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled_corner_paths(frames, case):
    check_case(frames, case)


@pytest.mark.compiled
def test_compiled_deformed_and_tail(frames):
    check(*frames)
    result, _ = frames
    assert not np.array_equal(result.tangent[-1], result.tangent[0])


@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7])
def test_changed_sharing(tmp_path_factory, count):
    data = fan(np.float32, count)
    data['owner'][3, 0] = 0
    if count == 7:
        data['owner'][1, 0] = 10**12
        data['tri'][3, 1] = 0
        data['position'][-1, 1] = [1, 1, 1]
    result = compiled(data, tmp_path_factory)
    check(result, numpy_ref(**data))
    if count == 1:
        assert result.tangent[0, 0, 0, 1] < 0
    else:
        assert not result.valid[:, 3].any()
        assert result.tangent[-1, 0, 1, 1] > 0
