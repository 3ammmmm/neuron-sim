"""Independent dense point-line dynamics and unconstrained motions.

Check the two physical execution paths against the reference and closed-form motions.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.max_point_line.reference import run
from neuron_sim.constraint.maximal.max_point_line.reference import run as reference
from tests.support import compiled
from tests.support.chip_probe import resources


def _scene(dtype, count=1):
    rng = np.random.default_rng(3609)
    shape = (count, 2, 3)
    quat = rng.normal(size=(count, 2, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    factor = rng.uniform(-0.5, 0.5, (*shape, 3))
    data = dict(xpos=rng.uniform(-0.4, 0.4, shape), xquat=quat, local_anchor=rng.uniform(-0.3, 0.3, shape),
                local_axis=rng.normal(size=(count, 3)), velocity=rng.uniform(-1, 1, shape),
                omega=rng.uniform(-1, 1, shape), inv_mass=rng.uniform(0.5, 1.5, (count, 2)),
                inv_inertia=factor @ factor.swapaxes(-1, -2) + np.diag([0.4, 0.7, 1.1]),
                dt=rng.uniform(0.025, 0.1, count), beta=rng.uniform(0, 0.05, count))
    return {name: value.astype(dtype) for name, value in data.items()} | {'valid': np.ones(count, bool)}


def _aligned(dtype):
    data = _scene(dtype)
    for name in ('xpos', 'local_anchor', 'velocity', 'omega'):
        data[name].fill(0)
    data['local_axis'][:] = [2, 0, 0]
    data['xquat'][:] = [1, 0, 0, 0]
    data['inv_mass'][:] = 1
    data['inv_inertia'][:] = np.eye(3)
    data['dt'][:] = 0.125
    data['beta'][:] = 0.25
    return data


def _dense(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_mass, inv_inertia, beta, dt, valid):
    rotations = np.empty((2, 3, 3))
    inverse = np.zeros((12, 12))
    for body, start in enumerate((0, 6)):
        mujoco.mju_quat2Mat(rotations[body].ravel(), xquat[body])
        inverse[start:start + 3, start:start + 3] = inv_mass[body] * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
    offsets = np.einsum('bij,bj->bi', rotations, local_anchor)
    anchors = xpos + offsets
    gap = anchors[1] - anchors[0]
    axis = local_axis / np.linalg.norm(local_axis)
    tangent = np.cross(axis, np.eye(3)[1 if abs(axis[1]) < 0.5 else 2])
    tangent /= np.linalg.norm(tangent)
    frame = np.stack((axis, np.cross(tangent, axis), tangent)) @ rotations[0].T
    normals = frame[1:]
    error = normals @ gap
    basis = np.eye(12).reshape(12, 2, 6)
    points = basis[:, :, :3] + np.cross(basis[:, :, 3:], offsets)
    rotating = np.cross(basis[:, 0, None, 3:], normals) @ gap
    jacobian = normals @ (points[:, 1] - points[:, 0]).T + rotating.T
    response = jacobian @ inverse @ jacobian.T
    twist = np.hstack((velocity, omega)).ravel()
    rates = jacobian @ twist
    disabled = not valid or np.linalg.matrix_rank(response) < 2
    impulse = np.zeros(2) if disabled else np.linalg.solve(response, -rates - beta / dt * error)
    after = (twist + inverse @ jacobian.T @ impulse).reshape(2, 6)
    position, orientation = xpos.copy(), xquat.copy()
    for body in (0, 1):
        if not disabled and (inv_mass[body] or inv_inertia[body].any()):
            position[body] += dt * after[body, :3]
            mujoco.mju_quatIntegrate(orientation[body], rotations[body].T @ after[body, 3:], dt)
    return dict(anchors=anchors, frame=frame, error=error, row_velocity=rates, response=response,
                impulse=impulse, velocity=after[:, :3], omega=after[:, 3:], xpos=position,
                xquat=orientation, no_response=disabled)


def _reference_check(data):
    before = {name: value.copy() for name, value in data.items()}
    rows = [_dense(**{name: value[index].astype(np.float64) for name, value in data.items()})
            for index in range(len(data['valid']))]
    result = run(**data)
    dtype = data['xpos'].dtype
    peak = 0
    for name, value in data.items():
        np.testing.assert_array_equal(value, before[name])
    for name in rows[0]:
        actual = getattr(result, name)
        expected = np.array([row[name] for row in rows])
        assert actual.shape == expected.shape
        if name == 'no_response':
            assert actual.dtype == np.bool_
            np.testing.assert_array_equal(actual, expected)
        else:
            assert actual.dtype == dtype
            ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
            assert ratio.max() <= 1, (name, ratio.max(), ratio.argmax())
            peak = max(peak, ratio.max())
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(-2, -1))
    frozen = fixed | result.no_response[:, None]
    for name in ('velocity', 'omega', 'xpos', 'xquat'):
        assert getattr(result, name)[frozen].tobytes() == before[name][frozen].tobytes()
    np.testing.assert_array_equal(result.impulse[result.no_response], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_pair(dtype, count):
    data = _scene(dtype, count)
    for _ in range(2):
        result = _reference_check(data)
        assert not result.no_response.any()
        assert np.any(result.response[:, 0, 1] != 0)
        for name in ('xpos', 'xquat', 'velocity', 'omega'):
            data[name] = getattr(result, name)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('end', [0, 1])
def test_prescribed_end(dtype, end):
    data = _scene(dtype, 7)
    data['inv_mass'][:, end] = 0
    data['inv_inertia'][:, end] = 0
    assert not _reference_check(data).no_response.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [-2, 0, 3])
def test_free_slide_and_relative_rotation(dtype, speed):
    data = _aligned(dtype)
    data['xquat'][0, 0] = [0.5, 0.5, 0.5, 0.5]
    data['xpos'][0, 1, 1] = 4
    data['velocity'][0, 1, 1] = speed
    data['omega'][0, 1] = [1, -2, 3]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.omega, data['omega'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    assert result.xpos[0, 1, 1] == 4 + speed / 8
    assert not np.array_equal(result.xquat[0, 1], data['xquat'][0, 1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_common_rigid_motion(dtype):
    data = _aligned(dtype)
    data['local_anchor'][0] = [[1, 1, 0], [0, 1, 0]]
    data['xpos'][0, 1] = [3, 0, 0]
    data['omega'][:] = [0, 0, 2]
    data['velocity'][0] = [[1, 2, 3], [1, 8, 3]]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.row_velocity, 0)
    np.testing.assert_array_equal(result.impulse, 0)
    assert not result.no_response.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bias_both_normals(dtype):
    data = _aligned(dtype)
    data['xpos'][0, 1] = [0, 1, -2]
    data['inv_mass'].fill(0.5)
    data['inv_inertia'].fill(0)
    result = _reference_check(data)
    np.testing.assert_array_equal(result.impulse, [[-2, 4]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_no_response(dtype):
    data = _scene(dtype, 7)
    data['valid'][1] = False
    data['dt'][1] = 0
    data['inv_mass'][2:4] = 0
    data['inv_inertia'][2:4] = 0
    data['inv_inertia'][3, 1, 2, 2] = 1
    result = _reference_check(data)
    np.testing.assert_array_equal(result.no_response, [False, True, True, True, False, False, False])
    assert result.response[3].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['local_axis', 'dt', 'valid'])
def test_invalid_input(dtype, field):
    data = _aligned(dtype)
    data[field] = np.zeros_like(data[field], dtype=dtype)
    with pytest.raises(ValueError):
        run(**data)


BOUND = 16 * np.finfo(np.float32).eps
STATE = ('velocity', 'omega', 'xpos', 'xquat')


def _compiled(data, folder):
    from nki import _config

    from neuron_sim.constraint.maximal.max_point_line import kernel as device
    from neuron_sim.runtime import conv as _conv
    compiler = compiled.namespace()
    kernel = device.build()
    host = device._data(**data)
    chunks = []
    for index, batch in enumerate(kernel.batches(host)):
        target = folder / str(index)
        target.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](kernel.function, *batch, artifacts_dir=str(target),
                                                    simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (target / 'log-neuron-cc.txt').read_text()
        report = resources(target)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions'] == kernel.instructions
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        chunks.append(outputs)
    assert len(chunks) == (host.nenv + 127) // 128
    result = []
    for name, arrays in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        shape = getattr(host, name).shape
        value = np.concatenate(arrays).reshape(-1, *shape[1:])[:host.nenv]
        result.append(value.astype(bool) if name == 'no_response' else value)
    return device.PointLineResult(*result)


def _kernel_check(level, folder, data):
    from neuron_sim.constraint.maximal.max_point_line import kernel as device
    actual = device.run(**data) if level == 'nki' else _compiled(data, folder)
    expected = reference(**data)
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.no_response, expected.no_response, strict=True)
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(-2, -1))
    unchanged = fixed | expected.no_response[:, None]
    for name in STATE:
        np.testing.assert_array_equal(getattr(actual, name)[unchanged].view(np.uint32),
                                      data[name][unchanged].view(np.uint32))
    np.testing.assert_array_equal(actual.impulse[expected.no_response].view(np.uint32), 0)
    ratios = {}
    for name in expected._fields[:-1]:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        target = want.astype(np.float64)
        ratios[name] = float(np.max(np.abs(got - target) / ((np.abs(target) + 1) * BOUND)))
        assert ratios[name] <= 1, (name, ratios[name])
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
@pytest.mark.parametrize('count', [7, 129])
def test_coupled_rows(level, tmp_path, count):
    data = _scene(np.float32, count)
    result = _kernel_check(level, tmp_path, data)
    assert not result.no_response.any()
    assert np.any(result.response[:, 0, 1] != 0)
    assert np.all(np.any(result.omega != data['omega'], axis=(0, 2)))
    assert not np.array_equal(result.xpos[0], result.xpos[-1])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_new_frame(level, tmp_path):
    data = _scene(np.float32, 7)
    first = _kernel_check(level, tmp_path / 'first', data)
    data.update({name: getattr(first, name) for name in STATE})
    data['local_axis'][:] = [0.3, -1.5, 0.4]
    second = _kernel_check(level, tmp_path / 'second', data)
    assert not np.array_equal(first.frame, second.frame)
    assert not np.array_equal(first.anchors, second.anchors)
    assert not np.array_equal(first.response, second.response)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
@pytest.mark.parametrize('end', [0, 1])
def test_prescribed_motion(level, tmp_path, end):
    data = _scene(np.float32, 7)
    data['inv_mass'][:, end] = 0
    data['inv_inertia'][:, end] = 0
    data['velocity'][0, end, 0] = -0.
    result = _kernel_check(level, tmp_path, data)
    assert not result.no_response.any()
    assert np.any(result.xpos[:, 1-end] != data['xpos'][:, 1-end])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_no_axial_or_orientation_lock(level, tmp_path):
    data = _aligned(np.float32)
    data['xquat'][0, 0] = [0.5, 0.5, 0.5, 0.5]
    data['xpos'][0, 1] = [0, 4, 0]
    data['velocity'][0, 1] = [0, -3, 0]
    data['omega'][0, 1] = [1, -2, 3]
    result = _kernel_check(level, tmp_path, data)
    assert not result.no_response[0]
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.omega, data['omega'])
    np.testing.assert_array_equal(result.xpos[0, 1], [0, 3.625, 0])
    assert not np.array_equal(result.xquat[0, 1], data['xquat'][0, 1])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_moving_normal(level, tmp_path):
    data = _aligned(np.float32)
    data['local_anchor'][0] = [[1, 1, 0], [0, 1, 0]]
    data['xpos'][0, 1, 0] = 3
    data['omega'][:] = [0, 0, 2]
    data['velocity'][0] = [[1, 2, 3], [1, 8, 3]]
    result = _kernel_check(level, tmp_path, data)
    np.testing.assert_array_equal(result.row_velocity, 0)
    np.testing.assert_array_equal(result.impulse, 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_transverse_bias(level, tmp_path):
    data = _aligned(np.float32)
    data['xpos'][0, 1] = [3, 1, -2]
    data['inv_mass'].fill(0.5)
    data['inv_inertia'].fill(0)
    data['velocity'][0, 1, 0] = 2
    result = _kernel_check(level, tmp_path, data)
    np.testing.assert_allclose(result.impulse, [[-2, 4]], rtol=BOUND, atol=BOUND)
    np.testing.assert_allclose(result.velocity[0, :, 1:], [[1, -2], [-1, 2]], rtol=BOUND, atol=BOUND)
    np.testing.assert_array_equal(result.velocity[0, :, 0], [0, 2])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_disabled_and_rank_loss(level, tmp_path):
    data = _scene(np.float32, 7)
    data['valid'][1] = False
    data['dt'][1] = 0
    data['local_axis'][1] = 0
    data['inv_mass'][2:4] = 0
    data['inv_inertia'][2:4] = 0
    data['inv_inertia'][3, 1, 2, 2] = 1
    result = _kernel_check(level, tmp_path, data)
    np.testing.assert_array_equal(result.no_response, [False, True, True, True, False, False, False])
    assert result.response[3].any()
