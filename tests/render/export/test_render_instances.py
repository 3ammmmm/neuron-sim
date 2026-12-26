"""Independent homogeneous and triangle references for external instances.

Current-frame instance transforms on NKI and trn2 compiler simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.render.export.render_instances import reference as render_instances
from neuron_sim.render.export.render_instances import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def rotations(rng, shape, dtype):
    matrices = np.empty((*shape, 3, 3))
    for index in np.ndindex(shape):
        quat = rng.normal(size=4)
        mujoco.mju_quat2Mat(matrices[index].ravel(), quat / np.linalg.norm(quat))
    return matrices.astype(dtype)


def scene(dtype, nenv=7):
    rng = np.random.default_rng(31)
    return dict(xpos=rng.normal(size=(nenv, 3, 3)).astype(dtype), xmat=rotations(rng, (nenv, 3), dtype),
                bodyid=np.array([2, -1, 0, 2, 1], np.int32), local_pos=rng.normal(size=(5, 3)).astype(dtype),
                local_mat=rotations(rng, (5,), dtype), scale=np.array([[2, 1, .5], [-1, 3, 2], [1, 1, 1],
                                                                     [.4, -2, 3], [-2, -1, .5]], dtype),
                instance_id=np.array([41, 2**35, 17, 8, 901]), visible=rng.random((nenv, 5)) > .3)


def pose(pos, mat):
    result = np.eye(4)
    result[:3, 3] = pos
    result[:3, :3] = mat
    return result


def compare(actual, expected, dtype, field='geom_xmat'):
    testing.assert_fields({field: actual}, {field: expected}, 'kinematics', dtype=dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('order', [[0, 1, 2, 3, 4], [3, 0, 4, 2, 1]])
def test_homogeneous_and_identity(dtype, nenv, order):
    inputs = scene(dtype, nenv)
    for key in ('bodyid', 'local_pos', 'local_mat', 'scale', 'instance_id'):
        inputs[key] = inputs[key][order]
    inputs['visible'] = inputs['visible'][:, order]
    for array in inputs.values():
        array.flags.writeable = False
    output = render_instances.run(**inputs)
    expected = np.empty((nenv, 5, 4, 4))
    for env, row in np.ndindex(nenv, 5):
        body = inputs['bodyid'][row]
        parent = np.eye(4) if body == -1 else pose(inputs['xpos'][env, body], inputs['xmat'][env, body])
        local = pose(inputs['local_pos'][row], inputs['local_mat'][row])
        expected[env, row] = parent @ local @ np.diag([*inputs['scale'][row], 1.])
    compare(output.world[..., :3, 3], expected[..., :3, 3], dtype, 'geom_xpos')
    compare(output.world[..., :3, :3], expected[..., :3, :3], dtype)
    np.testing.assert_array_equal(output.world[..., 3, :], expected[..., 3, :])
    compare(output.normal, np.linalg.inv(expected[..., :3, :3]).swapaxes(-1, -2), dtype)
    np.testing.assert_array_equal(output.instance_id, np.tile(inputs['instance_id'], (nenv, 1)), strict=True)
    np.testing.assert_array_equal(output.visible, inputs['visible'], strict=True)
    for array in (output.world, output.normal, output.instance_id, output.visible):
        assert array.flags.c_contiguous
        assert not any(np.shares_memory(array, source) for source in inputs.values())


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


@pytest.mark.parametrize('scale', [(1, 1, 1), (.5, 2, 3), (-2, .5, 1), (-1, -2, -3)])
def test_mesh_vertices_and_normals(dtype, scale):
    from neuron_sim.render.core.render_mesh import make_render_mesh

    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><freejoint/>
        <geom type="ellipsoid" size=".3 .5 .4" pos=".1 -.2 .3" quat=".8 .2 -.3 .4"/>
        </body></worldbody></mujoco>''')
    model = loader.put_model(source).cast(dtype)
    states = [mujoco.MjData(source) for _ in range(2)]
    states[1].qpos[:] = [.4, -.1, .2, .5, -.5, .5, .5]
    data = kinematics.run(model, loader.put_data(source, states, model, dtype=dtype))
    local = np.empty(9)
    mujoco.mju_quat2Mat(local, source.geom_quat[0])
    output = render_instances.run(data.xpos, data.xmat, model.geom_bodyid, model.geom_pos,
                                  local.reshape(1, 3, 3).astype(dtype), np.array([scale], dtype), np.array([73]))
    assert output.visible.all()
    mesh = make_render_mesh(model, segments=8)
    assert mesh.ntri > 0
    for env, state in enumerate(states):
        mujoco.mj_forward(source, state)
        expected = (mesh.tri_vert * scale) @ state.geom_xmat[0].reshape(3, 3).T + state.geom_xpos[0]
        world = output.world[env, 0]
        vertices = mesh.tri_vert @ world[:3, :3].T + world[:3, 3]
        compare(vertices, expected, dtype, 'geom_xpos')
        edges = expected[:, 1:] - expected[:, :1]
        outward = np.sign(np.prod(scale)) * unit(np.cross(edges[:, 0], edges[:, 1]))
        compare(unit(mesh.tri_normal @ output.normal[env, 0].T), outward, dtype, 'xaxis')


@pytest.mark.parametrize('row,axis', [(0, 0), (1, 1), (3, 2)])
def test_singular_is_local(dtype, row, axis):
    inputs = scene(dtype)
    inputs['scale'][row, axis] = -0.
    inputs['visible'] = np.array([True, True, False, True, True])
    with np.errstate(all='raise'):
        output = render_instances.run(**inputs)
    mask = np.tile(inputs['visible'], (7, 1))
    mask[:, row] = False
    np.testing.assert_array_equal(output.visible, mask, strict=True)
    np.testing.assert_array_equal(output.instance_id[:, row], inputs['instance_id'][row])
    np.testing.assert_array_equal(output.normal[:, row], 0)
    np.testing.assert_array_equal(output.world[:, row, :3, axis], 0)
    assert np.isfinite(output.world).all() and np.isfinite(output.normal).all()
    assert (np.linalg.matrix_rank(output.world[:, row, :3, :3]) == 2).all()
    assert (np.linalg.matrix_rank(output.normal[:, mask[0]]) == 3).all()


@pytest.mark.parametrize('count', [0, 1])
def test_no_bodies(dtype, count):
    output = render_instances.run(np.empty((2, 0, 3), dtype), np.empty((2, 0, 3, 3), dtype),
                                  np.full(count, -1, np.int32), np.zeros((count, 3), dtype),
                                  np.tile(np.eye(3, dtype=dtype), (count, 1, 1)), np.ones((count, 3), dtype),
                                  np.arange(count, dtype=np.int32))
    np.testing.assert_array_equal(output.world, np.tile(np.eye(4, dtype=dtype), (2, count, 1, 1)), strict=True)
    np.testing.assert_array_equal(output.normal, np.tile(np.eye(3, dtype=dtype), (2, count, 1, 1)), strict=True)
    assert output.visible.shape == output.instance_id.shape == (2, count)
    assert output.visible.all()


@pytest.mark.parametrize('key,value', [('bodyid', np.array([0, 1, 2, -2, 0])), ('bodyid', np.arange(5)),
                                       ('instance_id', np.arange(4)), ('visible', np.ones((1, 5), bool)),
                                       ('scale', np.full((5, 3), np.inf))])
def test_invalid_rows(key, value):
    inputs = scene(np.float64)
    inputs[key] = value
    with pytest.raises(ValueError, match=key):
        render_instances.run(**inputs)


@pytest.fixture(scope='module')
def model():
    source = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body/><body/></worldbody></mujoco>')
    return loader.put_model(source).cast(np.float32)


@pytest.fixture(scope='module')
def compile_trn2():
    return compiled_support.namespace()['compile_trn2']


def inputs(nenv, case):
    table = scene(np.float32, nenv)
    frame = SimpleNamespace(nenv=nenv, **{name: table.pop(name) for name in ('xpos', 'xmat', 'visible')})
    if case == 'identity':
        frame.xmat[:] = np.eye(3)
        table['local_mat'][:] = np.eye(3)
        table['scale'][:] = 1
        frame.visible = None
    elif case == 'reordered':
        order = [3, 4, 1, 0, 2]
        table = {name: values[order] for name, values in table.items()}
        table['instance_id'] = np.array([-17, 2**31 - 1, 0, -2**31, 91], np.int32)
        frame.visible = frame.visible[:, order]
    elif case == 'broadcast':
        frame.visible = np.array([True, False, True, False, True])
        table['instance_id'] = np.array([2**64 - 1, 2**48 + 7, 0, 4, 9], np.uint64)
    elif case.startswith('zero'):
        axis = int(case[-1])
        table['scale'][3, axis] = 0
        frame.visible[:, 3] = True
    elif case == 'nonfinite':
        frame.xpos[0, 0] = [np.inf, np.nan, -np.inf]
        frame.xmat[nenv // 2, 2, 1, 0] = np.nan
        frame.xmat[-1, 1, 2, 1] = -np.inf
        table['scale'][3, 0] = 0
    return table, frame


def kernel_compare(name, actual, expected, indices):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    target = expected[finite].astype(np.float64)
    ratio = np.zeros(expected.shape, np.float64)
    ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
    peak = np.unravel_index(ratio.argmax(), ratio.shape)
    report = f'{name} ratio={ratio[peak]:.10g} env={indices[peak[0]]} row/component={tuple(map(int, peak[1:]))}'
    assert ratio[peak] <= 16 * np.finfo(np.float32).eps, report


def check(result, expected, table, indices):
    fixed = table['bodyid'] == -1
    collapsed = (table['scale'] == 0).any(axis=1)
    for name in ('instance_id', 'visible'):
        np.testing.assert_array_equal(getattr(result, name), getattr(expected, name)[indices], strict=True)
    for name in ('world', 'normal'):
        actual, reference = getattr(result, name), getattr(expected, name)[indices]
        kernel_compare(name, actual, reference, indices)
        np.testing.assert_array_equal(actual[:, fixed], reference[:, fixed])
    np.testing.assert_array_equal(result.world[..., 3, :], expected.world[indices, :, 3, :])
    np.testing.assert_array_equal(result.normal[:, collapsed], 0)
    assert not result.visible[:, collapsed].any()


def launch(kernel, args, level, compile_trn2, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    if level == 'level1':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert 0 < report['instructions']['DMA'] <= kernel.instructions['DMA']
    return outputs


@pytest.mark.parametrize('level', [pytest.param('level1', marks=[pytest.mark.simulator, pytest.mark.compiled]),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', [
    'identity', 'motion', 'reordered', 'broadcast', 'zero0', 'zero1', 'zero2', 'nonfinite',
])
def test_frames(model, compile_trn2, tmp_path, level, nenv, case):
    from neuron_sim.render.export.render_instances import kernel as render_instances
    from tests.support import kernel_contract_checks as _testing
    table, frame = inputs(nenv, case)
    kernel = render_instances.build(model, **table)
    assert kernel is render_instances.build(model, **table)
    frames = []
    for phase in range(3 if case == 'broadcast' else 2):
        if phase == 1:
            frame.xpos[-1] = [[31, 13, -7], [4, -7, 5], [-9, 1, -3]]
            frame.xmat[-1] = rotations(np.random.default_rng(131), (3,), np.float32)
            mask = True if frame.visible is None else frame.visible
            frame.visible = np.broadcast_to(mask, (nenv, kernel.count)).copy()
            frame.visible[-1] = ~frame.visible[-1]
        if phase == 2:
            frame.visible[-1] = ~frame.visible[-1]
        with np.errstate(invalid='ignore'):
            expected = numpy_ref.run(frame.xpos, frame.xmat, **table, visible=frame.visible)
        batches = []
        for batch, args in enumerate(kernel.batches(frame)):
            indices = np.arange(128) + 128 * batch
            indices[indices >= nenv] = 0
            raw = launch(kernel, args, level, compile_trn2, tmp_path / f'{phase}-{batch}')
            np.testing.assert_array_equal(raw[3][:, 0, :, 0], expected.visible[indices].astype(np.int32), strict=True)
            result = kernel.unpack(raw)
            check(result, expected, table, indices)
            batches.append(result)
        assert len(batches) == (nenv + 127) // 128
        frames.append(render_instances.RenderInstances(*(
            np.concatenate([getattr(part, name) for part in batches])[:nenv] for name in kernel.writes)))
        if level == 'level1':
            with _testing.simulator_only():
                retained = kernel.simulate(frame)
            check(retained, expected, table, np.arange(nenv))
    before, after = frames[:2]
    if case == 'broadcast':
        np.testing.assert_array_equal(frames[2].visible, before.visible)
        for name in ('world', 'normal', 'instance_id'):
            np.testing.assert_array_equal(getattr(frames[2], name), getattr(after, name), strict=True)
    for name in kernel.writes:
        np.testing.assert_array_equal(getattr(before, name)[:-1], getattr(after, name)[:-1], strict=True)
    np.testing.assert_array_equal(before.instance_id, after.instance_id, strict=True)
    for name in ('world', 'normal', 'visible'):
        assert not np.array_equal(getattr(before, name)[-1], getattr(after, name)[-1], equal_nan=True)
    linear = after.world[-1, :, :3, :3].astype(np.float64)
    valid = (table['scale'] != 0).all(axis=1)
    inverse_transpose = np.linalg.inv(linear[valid]).transpose(0, 2, 1)
    kernel_compare('inverse_transpose', after.normal[-1:, valid], inverse_transpose[None].astype(np.float32), [nenv - 1])
