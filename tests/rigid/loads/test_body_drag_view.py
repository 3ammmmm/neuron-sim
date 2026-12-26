"""World-axis reference and closed forms for body drag, then the runtime drag ports in NKI and compiled trn2 simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.rigid.loads.body_drag_view.reference import body_drag_view
from neuron_sim.rigid.loads.body_drag_view.reference import body_drag_view as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def sample(dtype, nenv=1, ids=(0,)):
    def vectors(count):
        return np.zeros((nenv, count, 3), dtype=dtype)

    return dict(xpos=vectors(3), xmat=np.tile(np.eye(3, dtype=dtype), (nenv, 3, 1, 1)),
                xipos=vectors(3), com_velocity=vectors(3), angular_velocity=vectors(3),
                body_id=np.array(ids, dtype=np.int32), local_pos=vectors(len(ids)),
                material_mat=np.tile(np.eye(3, dtype=dtype), (nenv, len(ids), 1, 1)),
                linear=np.ones_like(vectors(len(ids))), quadratic=vectors(len(ids)),
                flow_velocity=vectors(1)[:, 0], flow_gradient=vectors(3))


@pytest.mark.parametrize('wind, expected, power', [(2, 0, 0), (-1, -24, -72), (5, 24, -72)])
def test_uniform_flow(dtype, wind, expected, power):
    data = sample(dtype)
    data['com_velocity'][0, 0, 0] = 2
    data['flow_velocity'][0, 0] = wind
    data.update(linear=2, quadratic=2)
    result = body_drag_view(**data)
    np.testing.assert_array_equal(result.point_force, [[[expected, 0, 0]]])
    np.testing.assert_array_equal(result.body_power, [[power, 0, 0]])
    np.testing.assert_array_equal(result.body_torque, 0)


def test_spin_couple(dtype):
    data = sample(dtype, ids=(1, 1))
    data['angular_velocity'][0, 1, 2] = 3
    data['xipos'][0, 1] = [1, 2, 0]
    data.update(local_pos=[[3, 2, 0], [-1, 2, 0]])
    result = body_drag_view(**data)
    np.testing.assert_array_equal(result.relative_velocity, [[[0, 6, 0], [0, -6, 0]]])
    np.testing.assert_array_equal(result.body_force, 0)
    np.testing.assert_array_equal(result.body_torque, [[[0, 0, 0], [0, 0, -24], [0, 0, 0]]])
    np.testing.assert_array_equal(result.body_power, [[0, -72, 0]])


def test_material_null_axis(dtype):
    data = sample(dtype, 2)
    data.update(material_mat=[[0, -1, 0], [1, 0, 0], [0, 0, 1]], linear=[0, 2, 0], quadratic=[0, 0, 1])
    data['com_velocity'][:, 0] = [[0, 7, 0], [2, 7, -3]]
    result = body_drag_view(**data)
    np.testing.assert_array_equal(result.point_force, [[[0, 0, 0]], [[-4, 0, 9]]])
    np.testing.assert_array_equal(result.body_power[:, 0], [0, -35])


def test_affine_corotation(dtype):
    data = sample(dtype, ids=(2, 2))
    data['xpos'][0, 2] = [1, 4, -1]
    data['xipos'][0, 2] = [2, 3, 0]
    data['com_velocity'][0, 2] = [-5, 4, 0]
    data['angular_velocity'][0, 2] = [0, 0, 2]
    data['flow_velocity'][0] = [1, 0, 0]
    data['flow_gradient'][0] = [[0, -2, 0], [2, 0, 0], [0, 0, 0]]
    data.update(local_pos=[[1, -3, 0], [5, 2, 1]], quadratic=3)
    for field in body_drag_view(**data):
        np.testing.assert_array_equal(field, 0)


def world_reference(xpos, xmat, xipos, com_velocity, angular_velocity, body_id, local_pos,
                    material_mat, linear, quadratic, flow_velocity, flow_gradient):
    relative = np.zeros_like(local_pos)
    forces = np.zeros_like(local_pos)
    total = np.zeros_like(xpos)
    torque = np.zeros_like(xpos)
    power = np.zeros(xpos.shape[:2])
    force_scale = np.zeros_like(total)
    torque_scale = np.zeros_like(total)
    for env, origins in enumerate(xpos):
        for point, body in enumerate(body_id):
            index = env, point
            target = env, body
            position = origins[body] + xmat[target] @ local_pos[index]
            radius = position - xipos[target]
            velocity = com_velocity[target] + np.cross(angular_velocity[target], radius)
            wind = flow_velocity[env] + flow_gradient[env] @ position
            slip = relative[index] = velocity - wind
            resistance = np.zeros((3, 3))
            for axis, direction in enumerate(material_mat[index].T):
                world = xmat[target] @ direction
                weight = linear[index][axis] + quadratic[index][axis] * abs(world @ slip)
                resistance += weight * np.outer(world, world)
            force = forces[index] = -resistance @ slip
            moment = np.cross(radius, force)
            total[target] += force
            torque[target] += moment
            power[target] += force @ slip
            force_scale[target] += abs(force)
            torque_scale[target] += abs(moment)
    return (relative, forces, total, torque, power), (abs(relative), abs(forces), force_scale, torque_scale, abs(power))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_world_reference(dtype, nenv):
    data = sample(dtype, nenv, (2, 0, 2, 2, 0))
    rng = np.random.default_rng(9103)
    for name, field in data.items():
        if name in ('xmat', 'material_mat'):
            field[:] = np.linalg.qr(rng.normal(size=field.shape))[0]
        elif name != 'body_id':
            field[:] = rng.uniform(0 if name in ('linear', 'quadratic') else -1, 1, field.shape)
        field.flags.writeable = False
    inputs = {name: field.astype(np.float64) if field.dtype == dtype else field for name, field in data.items()}
    expected, scales = world_reference(**inputs)
    result = body_drag_view(**data)
    assert np.all(result.body_power <= 0)
    for actual, reference, scale in zip(result, expected, scales, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * float(np.finfo(dtype).eps) * (1 + scale)
        ratio = abs(actual.astype(np.float64) - reference) / bound
        assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    for field in result[2:]:
        np.testing.assert_array_equal(field[:, 1], 0)


def test_rigid_transform(dtype):
    data = sample(dtype, ids=(0, 0))
    data['xipos'][0, 0] = [1, 2, 3]
    data['com_velocity'][0, 0] = [1, 3, -2]
    data['angular_velocity'][0, 0] = [0, 1, 2]
    data['flow_gradient'][0] = [[1, 2, 0], [0, 0, -1], [1, 0, 1]]
    data['flow_velocity'][0] = [2, -1, 1]
    data.update(local_pos=[[2, 0, -1], [0, 1, 3]], linear=[2, 0, 1], quadratic=[1, 3, 0])
    before = body_drag_view(**data)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    shift = np.array([3, -4, 5], dtype=dtype)
    for name in ('xpos', 'xipos'):
        data[name] = data[name] @ rotation.T + shift
    for name in ('com_velocity', 'angular_velocity'):
        data[name] = data[name] @ rotation.T
    data['xmat'] = rotation @ data['xmat']
    data['flow_gradient'] = rotation @ data['flow_gradient'] @ rotation.T
    data['flow_velocity'] = data['flow_velocity'] @ rotation.T - data['flow_gradient'] @ shift
    after = body_drag_view(**data)
    for original, transformed in zip(before[:-1], after[:-1], strict=True):
        np.testing.assert_array_equal(transformed, original @ rotation.T)
    np.testing.assert_array_equal(after.body_power, before.body_power)


@pytest.mark.parametrize('nenv, ids', [(0, (1,)), (7, ())])
def test_empty(dtype, nenv, ids):
    result = body_drag_view(**sample(dtype, nenv, ids))
    assert result.point_force.shape == (nenv, len(ids), 3)
    assert result.body_power.shape == (nenv, 3)
    for field in result:
        np.testing.assert_array_equal(field, 0)


CASES = [('affine', 1), ('affine', 7), ('affine', 129), ('spin', 1), ('disabled', 7), ('corotation', 7)]
OWNERS = [(2, 0, 2, 2, 0), (0, 1, 0)]


def _inputs(case, nenv, ids):
    data = sample(np.float32, nenv, ids)
    if case == 'affine':
        rng = np.random.default_rng(9103 + len(ids))
        for name, field in data.items():
            if name in ('xmat', 'material_mat'):
                field[:] = np.linalg.qr(rng.normal(size=field.shape))[0]
            elif name != 'body_id':
                field[:] = rng.uniform(0 if name in ('linear', 'quadratic') else -1, 1, field.shape)
    elif case == 'spin':
        data['angular_velocity'][:, ids[0], 2] = 3
        data['xipos'][:, ids[0]] = [1, 2, 0]
        data['local_pos'][:] = [1, 2, 0]
        data['local_pos'][:, 0, 0] += 2
        data['local_pos'][:, 2, 0] -= 2
    elif case == 'disabled':
        data.update(material_mat=[[0, -1, 0], [1, 0, 0], [0, 0, 1]], linear=[0, 2, 0], quadratic=[0, 0, 1])
        data['com_velocity'][:] = [0, 7, 0]
        data['com_velocity'][1::2] = [2, 7, -3]
    else:
        data['xpos'][:] = [1, 4, -1]
        data['xipos'][:] = [2, 3, 0]
        data['com_velocity'][:] = [-5, 4, 0]
        data['angular_velocity'][:] = [0, 0, 2]
        data['flow_velocity'][:] = [1, 0, 0]
        data['flow_gradient'][:] = [[0, -2, 0], [2, 0, 0], [0, 0, 0]]
        data.update(local_pos=np.arange(3 * len(ids)).reshape(-1, 3), quadratic=3)
    return data


def _torque_scale(arm, force):
    arm = abs(arm.astype(np.float64))
    force = abs(force.astype(np.float64))
    force_scale = 1 + force
    left, right = [1, 2, 0], [2, 0, 1]
    products = arm[..., left] * force[..., right] + arm[..., right] * force[..., left]
    propagated = arm[..., left] * force_scale[..., right] + arm[..., right] * force_scale[..., left]
    return products + propagated


def _check(case, data, actual):
    expected = numpy_ref(**data)
    assert actual._fields == expected._fields
    ids = data['body_id']
    arm = data['xpos'][:, ids] - data['xipos'][:, ids]
    arm += np.einsum('epij,epj->epi', data['xmat'][:, ids],
                     np.broadcast_to(np.asarray(data['local_pos'], np.float32), arm.shape))
    scales = {}
    torque_scale = _torque_scale(arm, expected.point_force)
    for name, terms in [('body_force', expected.point_force), ('body_torque', torque_scale)]:
        scales[name] = np.zeros_like(expected.body_force, dtype=np.float64)
        np.add.at(scales[name], (slice(None), ids), abs(terms))
    for name, value, ref in zip(actual._fields, actual, expected, strict=True):
        assert value.dtype == ref.dtype == np.float32 and value.shape == ref.shape
        assert np.isfinite(value).all()
        reference = ref.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + scales.get(name, abs(reference)))
        ratio = abs(value - reference) / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, ratio.max())
        if case != 'affine':
            np.testing.assert_array_equal(value.view(np.uint32), ref.view(np.uint32))
    assert (actual.body_power <= 0).all()
    for field in actual[2:]:
        np.testing.assert_array_equal(field[:, list(set(range(3)) - set(ids))].view(np.uint32), 0)
    if case == 'spin':
        np.testing.assert_array_equal(actual.body_torque[0, ids[0]], [0, 0, -24])
        assert actual.body_power[0, ids[0]] == -72
    elif case == 'disabled':
        np.testing.assert_array_equal(actual.point_force[::2], 0)
        np.testing.assert_array_equal(actual.point_force[1, 0], [-4, 0, 9])
    elif case == 'corotation':
        for field in actual:
            np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('ids', OWNERS)
@pytest.mark.parametrize('case,nenv', [*CASES, ('affine', 2048)])
def test_nki(case, nenv, ids):
    from neuron_sim.rigid.loads.body_drag_view import kernel as drag
    from tests.support.kernel_contract_checks import simulator_only

    data = _inputs(case, nenv, ids)
    with simulator_only():
        actual = drag.body_drag_view(**data)
    _check(case, data, actual)


@pytest.mark.simulator
def test_nki_rejects_wrong_arm():
    from neuron_sim.rigid.loads.body_drag_view import kernel as drag
    from tests.support.kernel_contract_checks import simulator_only

    data = sample(np.float32)
    data['local_pos'][0, 0, 0] = 1
    data['com_velocity'][0, 0, 1] = 2
    wrong_pos = data['local_pos'].copy()
    wrong_pos[0, 0, 0] *= 1 + 1e-4
    with simulator_only():
        actual = drag.body_drag_view(**{**data, 'local_pos': wrong_pos})
    with pytest.raises(AssertionError, match='body_torque'):
        _check('affine', data, actual)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,ids', [(0, (1,)), (7, ())])
def test_nki_empty(nenv, ids, monkeypatch):
    from neuron_sim.rigid.loads.body_drag_view import kernel as drag

    def unexpected(*args):
        pytest.fail('empty view launched a kernel')

    monkeypatch.setattr(drag.DragKernel, 'simulate_batch', unexpected)
    data = sample(np.float32, nenv, ids)
    for value, ref in zip(drag.body_drag_view(**data), numpy_ref(**data), strict=True):
        np.testing.assert_array_equal(value, ref, strict=True)


@pytest.mark.compiled
@pytest.mark.parametrize('ids', OWNERS)
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(case, nenv, ids, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.rigid.loads.body_drag_view import kernel as drag
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    data = _inputs(case, nenv, ids)
    kernel = drag.build(ids, data['xpos'].shape[1])
    launches = []

    def compiled(*args):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        stats = resources(folder)
        assert Path(neff).stat().st_size > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
        assert stats['instructions']['Vector'] > 0 and stats['instructions']['DMA'] >= 16
        launches.append(stats)
        return outputs

    monkeypatch.setattr(kernel, 'simulate_batch', compiled)
    actual = kernel.run(*(data[name] for name in kernel.reads))
    assert len(launches) == (nenv + 127) // 128
    _check(case, data, actual)
