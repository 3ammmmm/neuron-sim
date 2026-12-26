"""Independent homogeneous-matrix reference for batched mount transforms.

Compare both device paths against the reference, including committed history.
"""

import itertools
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.sensors.models.sensor_mount_randomization.reference import sensor_mount_randomization, sensor_mount_world
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_unit(quat):
    return quat / np.linalg.norm(quat, axis=-1, keepdims=True)


def _reference_case(dtype, nenv):
    rng = np.random.default_rng(302)
    groups = np.array([1, 0, 1, 2, 0])
    nominal = (rng.normal(size=(5, 3)).astype(dtype), _reference_unit(rng.normal(size=(5, 4))).astype(dtype), groups)
    support = (rng.normal(size=(nenv, 3, 3)).astype(dtype), _reference_unit(rng.normal(size=(nenv, 3, 4))).astype(dtype))
    ids = np.arange(nenv, dtype=np.uint32)
    params = {}
    for channel, (name, count) in enumerate([('group', 3), ('sensor', 5)]):
        _, samples, _ = env_random_stream(492, ids, ids + 5, channel, ids, size=6 * count, dtype=dtype)
        params[name + '_samples'] = samples.reshape(nenv, count, 6)
        bounds = rng.uniform(0.01, 0.6, (count, 6, 2)).astype(dtype)
        bounds[..., 0] *= -1
        params[name + '_bounds'] = bounds
    return nominal, support, params


def _matrix(pos, quat):
    matrix = np.eye(4)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, _reference_unit(quat.astype(np.float64)))
    matrix[:3, :3] = rotation.reshape(3, 3)
    matrix[:3, 3] = pos
    return matrix


def _error_matrix(samples, bounds):
    unit = samples.astype(np.float64)
    delta = (1 - unit) * bounds[:, 0] + unit * bounds[:, 1]
    result = np.eye(4)
    result[:3, 3] = delta[:3]
    angle = np.linalg.norm(delta[3:])
    if angle:
        rx, ry, rz = delta[3:] / angle
        skew = np.array([[0, -rz, ry], [rz, 0, -rx], [-ry, rx, 0]])
        result[:3, :3] += np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
    return result


def _reference(nominal, support, params):
    pos, quat, groups = nominal
    xpos, xquat = support
    local = np.empty((len(xpos), len(pos), 4, 4))
    world = np.empty_like(local)
    for env in range(len(xpos)):
        for sensor, group in enumerate(groups):
            shared = _error_matrix(params['group_samples'][env, group], params['group_bounds'][group])
            micro = _error_matrix(params['sensor_samples'][env, sensor], params['sensor_bounds'][sensor])
            local[env, sensor] = shared @ _matrix(pos[sensor], quat[sensor]) @ micro
            world[env, sensor] = _matrix(xpos[env, group], xquat[env, group]) @ local[env, sensor]
    return local, world


def _reference_check(poses, expected, dtype):
    pos, quat = poses
    assert pos.dtype == quat.dtype == dtype
    assert pos.shape == (*expected.shape[:2], 3) and quat.shape == (*expected.shape[:2], 4)
    actual = np.empty_like(expected)
    for index in np.ndindex(pos.shape[:2]):
        actual[index] = _matrix(pos[index], quat[index])
    eps = np.finfo(dtype).eps
    norm_error = np.abs(np.linalg.norm(quat.astype(np.float64), axis=-1) - 1)
    ratio = np.abs(actual - expected) / (16 * eps * (np.abs(expected) + 1))
    peak = np.maximum(ratio.max(), norm_error.max() / (32 * eps))
    assert peak <= 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_matrix_chain(dtype, nenv):
    nominal, support, params = _reference_case(dtype, nenv)
    for array in (*nominal, *support, *params.values()):
        array.flags.writeable = False
    local = sensor_mount_randomization(*nominal, **params)
    world = sensor_mount_world(*local, nominal[2], *support)
    expected_local, expected_world = _reference(nominal, support, params)
    _reference_check(local, expected_local, dtype)
    _reference_check(world, expected_world, dtype)


def test_zero_and_endpoints(dtype):
    nominal, _, params = _reference_case(dtype, 7)
    nominal[0][0] = [-0., 0., -0.]
    nominal[1][0] = [1., -0., 0., -0.]
    params['group_bounds'].fill(0)
    params['sensor_bounds'].fill(0)
    zero = sensor_mount_randomization(*nominal, **params)
    for actual, base in zip(zero, nominal[:2], strict=True):
        assert actual.tobytes() == np.broadcast_to(base, actual.shape).tobytes()
    nominal[0].fill(0)
    params['group_bounds'][:, :3] = [-1.7, 0.2]
    params['group_samples'][::2] = 0
    params['group_samples'][1::2] = 1
    pos, _ = sensor_mount_randomization(*nominal, **params)
    np.testing.assert_array_equal(pos[::2], dtype(-1.7))
    np.testing.assert_array_equal(pos[1::2], dtype(0.2))


@pytest.mark.parametrize('shared', [True, False])
def test_single_perturbation_isolation(dtype, shared):
    nominal, support, params = _reference_case(dtype, 129)
    params['group_bounds'][:] = params['sensor_bounds'][:] = [-0.5, 0.5]
    params['group_samples'].fill(0.5)
    params['sensor_samples'].fill(0.5)
    samples = params['group_samples'] if shared else params['sensor_samples']
    samples[128, 1] = [0, 0.2, 1, 0.65, 1, 0.1]
    actual = sensor_mount_randomization(*nominal, **params)
    changed = np.zeros((129, 5), bool)
    changed[128, [0, 2] if shared else [1]] = True
    for field, base in zip(actual, nominal[:2], strict=True):
        np.testing.assert_array_equal(np.any(field != base, axis=-1), changed)
    _reference_check(actual, _reference(nominal, support, params)[0], dtype)


def test_resample_and_restore(dtype):
    nominal, support, params = _reference_case(dtype, 129)
    selected = np.isin(np.arange(129), [0, 64, 128])
    original = sensor_mount_randomization(*nominal, **params)
    expected = _reference(nominal, support, params)[0]
    for field in original:
        field.flags.writeable = False
    for key in ('group_samples', 'sensor_samples'):
        params[key][:] = 1 - params[key]
    expected[selected] = _reference(nominal, support, params)[0][selected]
    for key in ('group_samples', 'sensor_samples'):
        params[key][~selected] = np.nan
    updated = sensor_mount_randomization(*nominal, **params, current=original, selected=selected)
    _reference_check(updated, expected, dtype)
    replay = sensor_mount_randomization(*nominal, **params, current=updated, selected=selected)
    restored = sensor_mount_randomization(*nominal, current=replay, selected=selected, restore=True)
    again = sensor_mount_randomization(*nominal, current=restored, selected=selected, restore=True)
    for index, base in enumerate(nominal[:2]):
        assert updated[index].tobytes() == replay[index].tobytes()
        assert updated[index][~selected].tobytes() == original[index][~selected].tobytes()
        target = original[index].copy()
        target[selected] = base
        assert restored[index].tobytes() == again[index].tobytes() == target.tobytes()
        assert not np.shares_memory(restored[index], replay[index])


@pytest.mark.parametrize('nenv', [0, 7])
def test_empty_selection(dtype, nenv):
    nominal, _, params = _reference_case(dtype, nenv)
    current = sensor_mount_randomization(*nominal, **params)
    result = sensor_mount_randomization(*nominal, current=current, selected=np.zeros(nenv, bool))
    for field, before in zip(result, current, strict=True):
        np.testing.assert_array_equal(field, before, strict=True)


def test_invalid_inputs(dtype):
    nominal, _, params = _reference_case(dtype, 7)
    with pytest.raises(ValueError, match='boolean'):
        sensor_mount_randomization(*nominal, **params, selected=np.arange(7))
    with pytest.raises(ValueError, match='group index'):
        sensor_mount_randomization(*nominal[:2], [-1, 0, 1, 2, 0], **params)
    params['group_bounds'][0, 0] = [1, -1]
    with pytest.raises(ValueError, match='ordered'):
        sensor_mount_randomization(*nominal, **params)
    params['group_bounds'].fill(0)
    params['sensor_samples'][3, 1, 2] = np.nan
    with pytest.raises(ValueError, match='samples'):
        sensor_mount_randomization(*nominal, **params)


def _kernel_unit(values):
    return (values / np.linalg.norm(values, axis=-1, keepdims=True)).astype(np.float32)


def _kernel_case(nenv, seed):
    rng = np.random.default_rng(seed)
    nominal = (rng.uniform(-1, 1, (4, 3)).astype(np.float32), _kernel_unit(rng.normal(size=(4, 4))),
               np.array([2, 0, 2, 1], np.int32))
    support = (rng.uniform(-2, 2, (nenv, 3, 3)).astype(np.float32), _kernel_unit(rng.normal(size=(nenv, 3, 4))))
    params = dict(current=(rng.normal(size=(nenv, 4, 3)).astype(np.float32), _kernel_unit(rng.normal(size=(nenv, 4, 4)))))
    for name, count in (('group', 3), ('sensor', 4)):
        params[name + '_samples'] = rng.random((nenv, count, 6), dtype=np.float32)
        bounds = rng.uniform(.01, .65, (count, 6, 2)).astype(np.float32)
        bounds[..., 0] *= -1
        params[name + '_bounds'] = bounds
    return nominal, support, params


def _exact(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _kernel_check(actual, expected, label):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    reference = expected.astype(np.float64)
    error = np.abs(actual - reference)
    ratio = error / ((np.abs(reference) + 1) * (16 * np.finfo(np.float32).eps))
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio.max() <= 1, (label, worst, actual[worst], expected[worst])


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.sensors.models.sensor_mount_randomization import kernel as mounts

    kernel = mounts.build((4, 3))
    assert kernel.sbuf_peak <= 212984
    if request.param == 'level1':
        return kernel.simulate
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    batches_run = itertools.count()

    def compiled(data):
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(batches_run))
            folder.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            assert len(outputs) == 2 and all(tile.shape == (128, 1, 4, 7) for tile in outputs)
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        current, world = (np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True))
        return data.replace(current=current, world=world)

    return compiled


def _run(launch, nominal, support, params):
    from neuron_sim.sensors.models.sensor_mount_randomization import kernel as mounts

    data = mounts.prepare(*nominal, *support, **params)
    before = data.current.copy()
    expected = before.copy()
    for restore in (False, True):
        rows = data.selected & (data.restore == restore)
        if rows.any():
            inputs = dict(params, selected=rows, restore=restore)
            local = sensor_mount_randomization(*nominal, **inputs)
            expected[rows] = np.concatenate(local, axis=-1)[rows]
    world = sensor_mount_world(expected[..., :3], expected[..., 3:], nominal[2], *support)
    result = launch(data)
    _exact(data.current, before)
    _exact(result.current[~data.selected], before[~data.selected])
    restored = data.selected & data.restore
    _exact(result.current[restored], data.nominal[restored])
    _kernel_check(result.current[..., :3], expected[..., :3], 'local_pos')
    _kernel_check(result.current[..., 3:], expected[..., 3:], 'local_quat')
    _kernel_check(result.world[..., :3], world[0], 'world_pos')
    _kernel_check(result.world[..., 3:], world[1], 'world_quat')
    return result


@pytest.mark.simulator
def test_noncommuting(launch):
    nominal, support, params = _kernel_case(1, 13)
    params.pop('current')
    nominal[1][:] = _kernel_unit(np.array([1., 0., 1., 0.]))
    params['group_bounds'] = np.repeat([[0., 0., 0., 1.2, 0., 0.]], 2, axis=0).T
    params['sensor_bounds'] = np.repeat([[.2, 0., 0., 0., 0., -.85]], 2, axis=0).T
    _run(launch, nominal, support, params)


@pytest.mark.simulator
def test_shared_and_independent(launch):
    nominal, support, params = _kernel_case(7, 74)
    nominal[0][:] = nominal[0][0]
    nominal[1][:] = nominal[1][0]
    params['sensor_bounds'][[0, 2]] = 0
    actual = _run(launch, nominal, support, params)
    for field in (actual.current, actual.world):
        _exact(field[:, 0], field[:, 2])
        assert not np.array_equal(field[:, 0], field[:, 1])


@pytest.mark.simulator
def test_repeat_and_resample(launch):
    nominal, support, params = _kernel_case(7, 315)
    first = _run(launch, nominal, support, params).current
    params['current'] = first[..., :3], first[..., 3:]
    params['selected'] = np.arange(7) % 3 != 0
    params['sensor_samples'][1::2] = 1 - params['sensor_samples'][1::2]
    second = _run(launch, nominal, support, params).current
    _exact(second[::2], first[::2])
    assert not np.array_equal(second[1], first[1])


@pytest.mark.simulator
def test_dynamic_group_identity(launch):
    from neuron_sim.sensors.models.sensor_mount_randomization import kernel as mounts

    nominal, support, params = _kernel_case(7, 913)
    data = mounts.prepare(*nominal, *support, **params)
    ids = data.group_ids.copy()
    ids[1::2] = [1, 2, 0, 0]
    result = launch(data.replace(group_ids=ids))
    for start in (0, 1):
        rows = slice(start, None, 2)
        local = sensor_mount_randomization(*nominal[:2], ids[start], **params)
        world = sensor_mount_world(*local, ids[start], *support)
        _kernel_check(result.current[rows], np.concatenate(local, axis=-1)[rows], 'local')
        _kernel_check(result.world[rows], np.concatenate(world, axis=-1)[rows], 'world')


@pytest.mark.simulator
def test_restore_without_samples(launch):
    nominal, support, params = _kernel_case(11, 27)
    nominal[0][1, 0] = -0.
    params = dict(current=params['current'], selected=np.arange(11) % 2 == 0, restore=True)
    _run(launch, nominal, support, params)


@pytest.mark.simulator
def test_tail_mixed_commit(launch):
    nominal, support, params = _kernel_case(129, 514)
    params['selected'] = np.arange(129) % 3 != 0
    params['restore'] = np.arange(129) % 4 == 1
    for key in ('group_samples', 'sensor_samples'):
        params[key][~params['selected'] | params['restore']] = np.nan
    _run(launch, nominal, support, params)


@pytest.mark.simulator
def test_endpoints(launch):
    nominal, support, params = _kernel_case(7, 92)
    nominal[0][:] = 0
    nominal[1][:] = (1, 0, 0, 0)
    params['group_samples'][::2] = 1
    params['group_samples'][1::2] = 0
    params['group_bounds'][:, 3:] = 0
    params['sensor_bounds'] = 0
    result = _run(launch, nominal, support, params)
    for index in (0, 1):
        bound = params['group_bounds'][nominal[2], :3, 1 - index]
        actual = result.current[index::2, :, :3]
        _exact(actual, np.broadcast_to(bound, actual.shape))


@pytest.mark.simulator
def test_zero_errors(launch):
    nominal, support, params = _kernel_case(7, 37)
    nominal[0][0, 1] = -0.
    nominal[1][1] = (1., -0., 0., -0.)
    params.update(group_bounds=0, sensor_bounds=0)
    actual = _run(launch, nominal, support, params)
    _exact(actual.current, actual.nominal)
