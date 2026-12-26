"""Closed-form impulses and complex-step differentiation of signed distance.

Run the same point-plane rows through NKI and the lowered trn2 program.
"""

from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.max_point_plane.reference import run
from neuron_sim.constraint.maximal.max_point_plane import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _reference_scene(dtype, count=1):
    def batch(value):
        return np.broadcast_to(value, (count,) + np.shape(value)).astype(dtype)

    zeros = np.zeros((2, 3))
    return dict(xpos=batch(zeros), xquat=batch([[1, 0, 0, 0]] * 2), local_anchor=batch(zeros),
                local_normal=batch([0, 0, 1]), velocity=batch(zeros), omega=batch(zeros),
                inv_mass=batch([1, 2]), inv_inertia=batch([2 * np.eye(3), 3 * np.eye(3)]),
                beta=batch(0.25), dt=batch(0.125), valid=np.ones(count, bool))


def _reference_random(dtype, count):
    rng = np.random.default_rng(37037)
    data = _reference_scene(dtype, count)
    for name in ('xquat', 'local_normal'):
        vector = rng.normal(size=data[name].shape)
        data[name][:] = vector / np.linalg.norm(vector, axis=-1, keepdims=True)
    for name in ('xpos', 'local_anchor', 'velocity', 'omega'):
        data[name][:] = rng.uniform(-0.75, 0.75, data[name].shape)
    factor = rng.normal(0, 0.35, data['inv_inertia'].shape)
    data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + np.eye(3)
    data['inv_mass'][:] = rng.uniform(0.5, 1.5, (count, 2))
    data['dt'][:] = rng.uniform(0.05, 0.15, count)
    data['beta'][:] = rng.uniform(0, 0.15, count)
    return data


def _rotate(vector, quat):
    result = np.empty(3)
    mujoco.mju_rotVecQuat(result, vector, quat)
    return result


def _distance_row(xpos, arms, normal):
    """Perturb each COM and rotate each frame about world coordinate axes."""
    step = 1e-20j
    row = np.empty((2, 6))
    for body in range(2):
        for axis in range(3):
            centers = xpos.astype(complex)
            centers[body, axis] += step
            start, end = centers + arms
            row[body, axis] = ((end - start) @ normal).imag / step.imag

            rotation = np.eye(3, dtype=complex)
            plane = [(axis + 1) % 3, (axis + 2) % 3]
            rotation[np.ix_(plane, plane)] = [[np.cos(step), -np.sin(step)], [np.sin(step), np.cos(step)]]
            offsets = arms.astype(complex)
            offsets[body] = rotation @ arms[body]
            start, end = xpos + offsets
            direction = rotation @ normal if body == 0 else normal
            row[body, axis + 3] = ((end - start) @ direction).imag / step.imag
    return row.ravel()


def _reference(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_normal, beta, dt, valid):
    arms = np.array([_rotate(anchor, quat) for anchor, quat in zip(local_anchor, xquat, strict=True)])
    normal = _rotate(local_normal, xquat[0])
    anchors = xpos + arms
    distance = (anchors[1] - anchors[0]) @ normal
    row = _distance_row(xpos, arms, normal)
    inverse = np.zeros((12, 12))
    for body, offset in enumerate((0, 6)):
        inverse[offset:offset + 3, offset:offset + 3] = inv_mass[body] * np.eye(3)
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = inv_inertia[body]
    twist = np.hstack((velocity, omega)).ravel()
    speed = row @ twist
    response = row @ inverse @ row
    solve = valid and response > 0
    impulse = -(speed + beta * distance / dt) / response if solve else 0.
    updated = (twist + inverse @ (row * impulse)).reshape(2, 6)
    return (anchors, normal, distance, row.reshape(2, 6)[:, 3:], speed, response, impulse,
            updated[:, :3], updated[:, 3:], not solve)


def _reference_check(data):
    before = {key: value.copy() for key, value in data.items()}
    rows = [_reference(**{key: value[index].astype(float) for key, value in data.items()})
            for index in range(len(data['valid']))]
    with np.errstate(all='raise'):
        result = run(**data)
    for key, value in before.items():
        assert data[key].tobytes() == value.tobytes()
    dtype = data['xpos'].dtype
    for name, actual, column in zip(result._fields, result, zip(*rows, strict=True), strict=True):
        expected = np.asarray(column)
        if name == 'no_response':
            np.testing.assert_array_equal(actual, expected, strict=True)
            continue
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + abs(expected))
        ratio = np.max(abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (name, ratio)
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(-2, -1))
    unchanged = fixed | result.no_response[:, None]
    for name in ('velocity', 'omega'):
        assert getattr(result, name)[unchanged].tobytes() == data[name][unchanged].tobytes()
    assert not result.impulse[result.no_response].any()
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_distance_derivative_and_dense_response(dtype, count):
    _reference_check(_reference_random(dtype, count))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_eccentric_closed_form(dtype):
    data = _reference_scene(dtype)
    data['xpos'][0, 1] = [2, -1, 0.5]
    data['local_anchor'][0] = [[1, 0, 0], [0, 1, 0]]
    data['velocity'][0, 1, 2] = 1
    data['omega'][0] = [[0, 1, 0], [3, 0, 0]]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.angular, [[[0, 2, 0], [1, 0, 0]]])
    np.testing.assert_array_equal(result.speed, [6])
    np.testing.assert_array_equal(result.response, [14])
    np.testing.assert_array_equal(result.impulse, [-0.5])
    np.testing.assert_array_equal(result.velocity, [[[0, 0, 0.5], [0, 0, 0]]])
    np.testing.assert_array_equal(result.omega, [[[0, -1, 0], [1.5, 0, 0]]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotating_normal_not_frozen(dtype):
    data = _reference_scene(dtype)
    data['xpos'][0, 1, 0] = 2
    data['omega'][0, 0, 1] = 3
    data['inv_mass'][:] = 0
    data['inv_inertia'][:, 1] = 0
    result = _reference_check(data)
    frozen_rate = (data['velocity'][0, 1] - data['velocity'][0, 0]) @ data['local_normal'][0]
    assert frozen_rate == 0 and result.speed[0] == 6
    assert result.response[0] == 8 and result.impulse[0] == -0.75
    assert not result.omega.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('side', [-1, 1])
def test_bilateral_bias_and_free_motion(dtype, side):
    data = _reference_scene(dtype)
    data['xpos'][0, 1, 2] = 1.5 * side
    data['velocity'][0] = [[1, 2, 0], [-2, 3, 0]]
    data['omega'][0] = [[1, -2, 3], [4, 3, -1]]
    result = _reference_check(data)
    assert result.impulse[0] == -side
    np.testing.assert_array_equal(result.velocity[..., :2], data['velocity'][..., :2])
    np.testing.assert_array_equal(result.omega, data['omega'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_rhs_is_solvable(dtype):
    data = _reference_scene(dtype, 2)
    data['velocity'][1, 1] = [1, 2, 0]
    data['omega'][1, 1] = [2, 3, 4]
    result = _reference_check(data)
    assert not result.no_response.any() and not result.impulse.any()
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.omega, data['omega'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_fixed_disabled_and_singular(dtype):
    data = _reference_random(dtype, 129)
    for key in ('inv_mass', 'inv_inertia'):
        data[key][::5, 0] = 0
        data[key][1::5, 1] = 0
        data[key][2::5] = 0
    data['valid'][3::5] = False
    data['dt'][3::5] = 0
    data['inv_mass'][4] = 0
    data['xpos'][4] = data['local_anchor'][4] = 0
    data['omega'][2] = -0.
    result = _reference_check(data)
    assert result.no_response[4]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shift_plane_origin_in_plane(dtype):
    data = _reference_scene(dtype)
    data['xpos'][0, 1] = [2, -1, 0.5]
    data['omega'][0, 0] = [1, 2, 3]
    original = _reference_check(data)
    data['local_anchor'][0, 0] = [5, -3, 0]
    shifted = _reference_check(data)
    for first, second in zip(original[1:], shifted[1:], strict=True):
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_successive_frames(dtype):
    data = _reference_random(dtype, 7)
    local_inverse = data['inv_inertia'].astype(float)
    for frame in range(6):
        data['valid'][:] = (np.arange(7) + frame) % 4 != 0
        for index, body in np.ndindex(7, 2):
            rotation = np.empty((3, 3))
            mujoco.mju_quat2Mat(rotation.ravel(), data['xquat'][index, body].astype(float))
            data['inv_inertia'][index, body] = rotation @ local_inverse[index, body] @ rotation.T
        result = _reference_check(data)
        data['velocity'], data['omega'] = result.velocity, result.omega
        data['xpos'] += data['dt'][:, None, None] * result.velocity
        for index, step in enumerate(data['dt']):
            for body in range(2):
                delta = np.array([1., 0., 0., 0.])
                mujoco.mju_quatIntegrate(delta, result.omega[index, body].astype(float), step)
                quat = data['xquat'][index, body].astype(float)
                mujoco.mju_mulQuat(quat, delta, quat.copy())
                data['xquat'][index, body] = quat / np.linalg.norm(quat)


levels = pytest.mark.parametrize('level', ['nki', 'compiled'])


def _kernel_scene(count=1):
    def batch(value):
        return np.broadcast_to(value, (count, *np.shape(value))).astype(np.float32)

    return dict(xpos=batch([[0, 0, 0], [2, -1, .5]]), xquat=batch([[1, 0, 0, 0]] * 2),
                local_anchor=batch([[1, 0, 0], [0, 1, 0]]), local_normal=batch([0, 0, 1]),
                velocity=batch([[0, 0, 0], [0, 0, 1]]), omega=batch([[0, 1, 0], [3, 0, 0]]),
                inv_inertia=batch([2 * np.eye(3), 3 * np.eye(3)]), inv_mass=batch([1, 2]),
                beta=batch(.25), dt=batch(.125), valid=np.ones(count, bool))


def _kernel_random(count):
    data = _kernel_scene(count)
    rng = np.random.default_rng(137)
    for name in ('xquat', 'local_normal'):
        values = rng.normal(size=data[name].shape)
        data[name][:] = values / np.linalg.norm(values, axis=-1, keepdims=True)
    for name in ('xpos', 'local_anchor', 'velocity', 'omega'):
        data[name][:] = rng.uniform(-1, 1, data[name].shape)
    factor = rng.normal(size=data['inv_inertia'].shape)
    data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + np.eye(3)
    data['inv_mass'][:] = rng.uniform(.2, 2, (count, 2))
    data['dt'][:] = rng.uniform(.05, .2, count)
    data['beta'][:] = rng.uniform(0, .25, count)
    data['valid'][2::5] = False
    data['inv_mass'][::3, 0] = 0
    data['inv_inertia'][::3, 0] = 0
    return data


def _compiled(kernel, batch, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    compile_trn2 = compiled.namespace()['compile_trn2']
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['DMA'] == kernel.instructions['DMA']
    return outputs


def _execute(level, data, folder):
    from neuron_sim.constraint.maximal.max_point_plane import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    state = device.bind(**data)
    if level == 'nki':
        with _testing.simulator_only():
            kernel = device.build()
            result = kernel.simulate(state)
        return {name: getattr(result, name) for name in kernel.writes}
    kernel = device.build()
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    chunks = {name: [] for name in kernel.writes}
    for index, batch in enumerate(kernel.batches(state)):
        outputs = _compiled(kernel, batch, folder / str(index))
        for name, value in zip(kernel.writes, outputs, strict=True):
            if name == 'no_response':
                assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
                value = value.astype(bool)
            chunks[name].append(value.reshape(128, *getattr(state, name).shape[1:]))
    return {name: np.concatenate(parts)[:state.nenv] for name, parts in chunks.items()}


def _kernel_check(level, data, folder):
    expected = numpy_ref.run(**data)
    actual = _execute(level, data, folder)
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(-1, -2))
    unchanged = fixed | expected.no_response[:, None]
    worst = (0., '', 0)
    max_error = 0.
    for name, reference in expected._asdict().items():
        value = actual[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype
        if name == 'no_response':
            np.testing.assert_array_equal(value, reference, strict=True)
            continue
        error = abs(value.astype(float) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float))))
        assert np.all(ratio <= 1), (name, ratio.max())
        row = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        worst = max(worst, (float(ratio.max()), name, int(row)))
        max_error = max(max_error, float(error.max()))
    for name in ('xpos', 'xquat'):
        assert actual[name].tobytes() == data[name].tobytes()
    for name in ('velocity', 'omega'):
        assert actual[name][unchanged].tobytes() == data[name][unchanged].tobytes()
    assert actual['impulse'][expected.no_response].tobytes() == expected.impulse[expected.no_response].tobytes()
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
@levels
def test_eccentric_pair(level, tmp_path):
    result = _kernel_check(level, _kernel_scene(), tmp_path)
    np.testing.assert_array_equal(result['angular'], [[[0, 2, 0], [1, 0, 0]]])
    np.testing.assert_array_equal(result['speed'], [6])
    np.testing.assert_array_equal(result['response'], [14])
    assert result['impulse'][0] < 0


@pytest.mark.simulator
@pytest.mark.compiled
@levels
def test_rotating_plane_only(level, tmp_path):
    data = _kernel_scene(7)
    data['xquat'][1::2, 0] = [.5, .5, .5, .5]
    data['local_anchor'][:] = 0
    data['inv_mass'][:] = 0
    data['inv_inertia'][:, 1] = 0
    data['velocity'][:] = 0
    data['beta'] = 0.
    data['local_normal'] = [0, 0, 1]
    result = _kernel_check(level, data, tmp_path)
    np.testing.assert_array_equal(result['normal'][:2], [[0, 0, 1], [1, 0, 0]])
    assert np.all(result['impulse'] != 0) and not result['no_response'].any()
    assert result['impulse'][0] * result['impulse'][1] < 0


@pytest.mark.simulator
@pytest.mark.compiled
@levels
def test_tangent_and_free_spin(level, tmp_path):
    data = _kernel_scene(2)
    data['velocity'][:] = [[3, -5, 2], [1, 7, 2]]
    data['velocity'][1, 1, 2] = -1
    data['omega'][:] = [[0, 0, 9], [0, 0, -3]]
    data['beta'] = 0.
    result = _kernel_check(level, data, tmp_path)
    assert not result['no_response'].any() and result['impulse'][0] == 0 < result['impulse'][1]
    np.testing.assert_array_equal(result['velocity'][..., :2], data['velocity'][..., :2])
    np.testing.assert_array_equal(result['omega'][..., 2], data['omega'][..., 2])
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(result[name][0], data[name][0])


@pytest.mark.simulator
@pytest.mark.compiled
@levels
def test_disabled_fixed_and_prescribed(level, tmp_path):
    data = _kernel_scene(7)
    data['valid'][::2] = False
    data['dt'][::2] = 0
    data['inv_mass'][1:3] = 0
    data['inv_inertia'][1:3] = 0
    data['inv_mass'][3, 0] = data['inv_mass'][5, 1] = 0
    data['inv_inertia'][3, 0] = data['inv_inertia'][5, 1] = 0
    data['velocity'][:, :, 0] = -0.
    data['omega'][:, :, 2] = -0.
    result = _kernel_check(level, data, tmp_path)
    np.testing.assert_array_equal(result['no_response'], [True, True, True, False, True, False, True])


@pytest.mark.simulator
@pytest.mark.compiled
@levels
@pytest.mark.parametrize('count', [7, 129])
def test_moving_frames(level, count, tmp_path):
    _kernel_check(level, _kernel_random(count), tmp_path)


@pytest.mark.simulator
@pytest.mark.compiled
@levels
def test_missing_angular_commit_is_detected(level, tmp_path):
    from neuron_sim.constraint.maximal.max_point_plane import kernel as device
    commit = device._commit

    def omit_second(context, base, delta):
        if base.slot == device.BINDING.reads.index('omega'):
            context.release(delta)
            return base
        return commit(context, base, delta)

    with patch.object(device, '_commit', omit_second), pytest.raises(AssertionError, match='omega'):
        _kernel_check(level, _kernel_scene(), tmp_path)
