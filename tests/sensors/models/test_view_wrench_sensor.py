"""Hand-computed channels and independent MuJoCo spatial transforms.

Exercise the same dynamic wrench packets in both NKI execution paths.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.sensors.models.view_wrench_sensor.reference import view_wrench_sensor
from tests.support import compiled

LIMIT = 16 * np.finfo(np.float32).eps


def check_thresholds(reading, bounds):
    near = np.any(abs(reading[..., None] - bounds) < LIMIT * (abs(bounds) + 1), axis=-1)
    assert near.sum() <= reading.size * .01


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def frame(dtype, nenv=1, nsensor=1):
    return dict(
        force=np.zeros((nenv, 3, 3), dtype), torque=np.zeros((nenv, 3, 3), dtype),
        point=np.zeros((nenv, 3, 3), dtype), xpos=np.zeros((nenv, 2, 3), dtype),
        xquat=np.tile(np.array([1, 0, 0, 0], dtype), (nenv, 2, 1)),
        source_id=np.zeros(nsensor, int), body_id=np.zeros(nsensor, int),
        mount_pos=np.zeros((nsensor, 3), dtype),
        mount_quat=np.tile(np.array([1, 0, 0, 0], dtype), (nsensor, 1)),
        matrix=np.tile(np.eye(6, dtype=dtype), (nsensor, 1, 1)), zero=np.zeros((nsensor, 6), dtype),
        bounds=np.tile(np.array([-100, 100], dtype), (nsensor, 6, 1)),
    )


@pytest.mark.parametrize('force,torque,point,expected', [
    ((0, 0, 0), (0, 0, 0), (1, 2, 3), [0, 0, 0, 0, 0, 0]),
    ((2, -3, 4), (0, 0, 0), (0, 0, 0), [2, -3, 4, 0, 0, 0]),
    ((0, 0, 0), (3, 2, -1), (9, 4, 2), [0, 0, 0, 3, 2, -1]),
    ((0, 3, 0), (1, 2, 4), (2, 0, 1), [0, 3, 0, -2, 2, 10]),
], ids=['zero', 'pure_force', 'pure_couple', 'eccentric'])
def test_channel_order_and_transport(dtype, force, torque, point, expected):
    data = frame(dtype)
    data['force'][0, 0], data['torque'][0, 0], data['point'][0, 0] = force, torque, point
    result = view_wrench_sensor(**data)
    for value in (result.raw, result.calibrated):
        np.testing.assert_array_equal(value, np.array([[expected]], dtype), strict=True)
    np.testing.assert_array_equal(result.saturated, np.zeros((1, 1, 6), bool), strict=True)


def test_rotated_offset(dtype):
    data = frame(dtype)
    data['xpos'][0, 0] = [1, 2, 3]
    data['xquat'][0, 0] = [.5, .5, .5, .5]
    data['mount_pos'][0] = [2, 0, 0]
    data['mount_quat'][0] = [0, 1, 0, 0]
    data['point'][0, 0] = [1, 2, 3]
    data['force'][0, 0] = [3, 4, 5]
    data['torque'][0, 0] = [1, 2, 3]
    result = view_wrench_sensor(**data)
    np.testing.assert_array_equal(result.raw, [[[4, -5, -3, 2, -9, 9]]])


def test_cross_calibration_and_limits(dtype):
    data = frame(dtype, 129)
    data['force'][:] = [4, 2, -1]
    data['torque'][:] = [3, -4, 5]
    data['zero'][:] = [1, -1, 2, 1, 0, 2]
    data['matrix'][0, 0, 4] = 2
    data['matrix'][0, 5, 1] = 3
    data['bounds'][:] = [-4.5, 10]
    data['force'][-1, 0, 0] = 4.5
    data['torque'][-1, 0, 2] = 3
    raw, calibrated, saturated = view_wrench_sensor(**data)
    expected = np.tile(np.array([-4.5, 3, -3, 2, -4, 10], dtype), (129, 1, 1))
    mask = np.zeros_like(expected, bool)
    mask[:-1, 0, [0, 5]] = True
    np.testing.assert_array_equal(raw[0, 0], [4, 2, -1, 3, -4, 5])
    np.testing.assert_array_equal(calibrated, expected, strict=True)
    np.testing.assert_array_equal(saturated, mask, strict=True)
    unclipped = expected.copy()
    unclipped[:-1, 0, [0, 5]] = [-5, 12]
    check_thresholds(unclipped, data['bounds'])


def spatial_reference(data):
    raw = np.empty((len(data['force']), len(data['source_id']), 6))
    origin, quat, rotation, wrench = np.empty(3), np.empty(4), np.empty(9), np.empty(6)
    for env, row in enumerate(raw):
        for sensor, (source, body) in enumerate(zip(data['source_id'], data['body_id'], strict=True)):
            mujoco.mju_mulPose(origin, quat, data['xpos'][env, body], data['xquat'][env, body],
                               data['mount_pos'][sensor], data['mount_quat'][sensor])
            mujoco.mju_quat2Mat(rotation, quat)
            spatial = np.r_[data['torque'][env, source], data['force'][env, source]]
            mujoco.mju_transformSpatial(wrench, spatial, 1, origin, data['point'][env, source], rotation)
            row[sensor] = np.r_[wrench[3:], wrench[:3]]
    reading = ((raw - data['zero'])[..., None, :] @ data['matrix'].transpose(0, 2, 1)).squeeze(-2)
    return raw, reading


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_bindings_against_mujoco(dtype, nenv):
    data = frame(dtype, nenv, 4)
    data['source_id'][:] = [2, 0, 2, 1]
    data['body_id'][:] = [0, 1, 1, 0]
    rng = np.random.default_rng(2900 + nenv)
    for name in ('force', 'torque', 'point', 'xpos', 'mount_pos', 'matrix', 'zero'):
        data[name][:] = rng.integers(-16, 17, data[name].shape) / 16
    for name in ('xquat', 'mount_quat'):
        quat = data[name]
        if dtype == np.float64:
            quat[:] = rng.choice([-.5, .5], quat.shape)
        else:
            quat[:] = rng.normal(size=quat.shape)
            quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    data['bounds'][:] = [-1.17, 1.43]
    reference = {key: value.astype(float) if value.dtype.kind == 'f' else value.copy()
                 for key, value in data.items()}
    raw, reading = spatial_reference(reference)
    lower, upper = reference['bounds'].transpose(2, 0, 1)
    result = view_wrench_sensor(**data)
    for key, value in data.items():
        np.testing.assert_array_equal(value, reference[key])
    mask = (reading < lower) | (reading > upper)
    np.testing.assert_array_equal(result.saturated, mask, strict=True)
    expected = np.minimum(upper, np.maximum(lower, reading))
    np.testing.assert_array_equal(result.calibrated[mask], expected[mask])
    check_thresholds(reading, reference['bounds'])
    for actual, target in ((result.raw, raw), (result.calibrated, expected)):
        assert actual.dtype == dtype and actual.shape == target.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, target)
        else:
            ratio = np.max(abs(actual - target) / (LIMIT * (abs(target) + 1)))
            assert ratio <= 1


@pytest.mark.parametrize('nenv,nsensor', [(0, 2), (7, 0)])
def test_empty_batch(dtype, nenv, nsensor):
    for value in view_wrench_sensor(**frame(dtype, nenv, nsensor)):
        assert value.shape == (nenv, nsensor, 6)


@pytest.mark.parametrize('field,value', [
    ('source_id', [-1]), ('source_id', [3]), ('body_id', [2]), ('body_id', [0.5]),
    ('mount_pos', np.zeros((1, 1, 3))), ('matrix', np.eye(6)), ('zero', np.zeros((1, 6), int)),
    ('bounds', np.ones((1, 6, 2))),
])
def test_invalid_configuration(field, value):
    data = frame(np.float64)
    data[field] = value
    with pytest.raises(ValueError):
        view_wrench_sensor(**data)


def _packet(nenv, seed):
    rng = np.random.default_rng(seed)

    def values(*tail):
        return rng.uniform(-.75, .75, (nenv, *tail)).astype(np.float32)

    def rotations(count):
        quat = values(count, 4)
        return quat / np.linalg.norm(quat, axis=-1, keepdims=True)

    return dict(force=values(3, 3), torque=values(3, 3), point=values(3, 3), xpos=values(2, 3),
                xquat=rotations(2), source_id=rng.integers(3, size=(nenv, 4)), body_id=rng.integers(2, size=(nenv, 4)),
                mount_pos=values(4, 3), mount_quat=rotations(4), matrix=values(4, 6, 6), zero=values(4, 6),
                bounds=values(4, 6, 2) + np.array([-1, 1], np.float32))


def _identity(nenv):
    packet = _packet(nenv, 19)
    for name in ('point', 'xpos', 'mount_pos', 'zero'):
        packet[name].fill(0)
    for name in ('xquat', 'mount_quat'):
        packet[name][:] = (1, 0, 0, 0)
    packet['matrix'][:] = np.eye(6)
    packet['bounds'][:] = (-100, 100)
    return packet


def _compare(actual, expected, label):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    reference = expected[finite].astype(np.float64)
    error = abs(actual[finite] - reference)
    ratio = error / (LIMIT * (abs(reference) + 1))
    assert ratio.max() <= 1


@pytest.fixture(params=('nki', pytest.param('trn2', marks=pytest.mark.compiled)))
def check(request, tmp_path, monkeypatch):
    from neuron_sim.sensors.models.view_wrench_sensor import kernel as sensor

    def launch(**packet):
        data = sensor.prepare(**packet)
        kernel = sensor.build(data.dimensions)
        assert kernel.sbuf_peak <= 212984
        if request.param == 'nki':
            result = kernel.simulate(data)
        else:
            monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
            compile_trn2 = compiled.namespace()['compile_trn2']
            batches = []
            for index, args in enumerate(kernel.batches(data)):
                folder = tmp_path / str(index)
                folder.mkdir()
                neff, tiles = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                for tile, dtype in zip(tiles, (np.float32, np.float32, np.int32), strict=True):
                    assert tile.shape == (128, 1, data.dimensions[-1], 6) and tile.dtype == dtype
                assert np.isin(tiles[2], (0, 1)).all()
                batches.append(tiles)
            assert len(batches) == (data.nenv + 127) // 128
            raw, calibrated, saturated = (np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True))
            result = data.replace(raw=raw, calibrated=calibrated, saturated=saturated.astype(bool))

        rows = []
        for env in range(data.nenv):
            inputs = {name: packet[name][env:env + 1] for name in kernel.reads[:5]}
            for name in kernel.reads[5:]:
                value = packet[name]
                inputs[name] = value[env] if value.ndim == getattr(data, name).ndim else value
            rows.append(view_wrench_sensor(**inputs))
        raw, calibrated, saturated = (np.concatenate(parts) for parts in zip(*rows, strict=True))
        reading = np.einsum('esij,esj->esi', data.matrix, raw - data.zero)
        near = np.any(abs(reading[..., None] - data.bounds) < LIMIT * (abs(data.bounds) + 1), axis=-1)
        assert near.sum() <= .01 * reading.size
        _compare(result.raw, raw, 'raw')
        _compare(result.calibrated, calibrated, 'calibrated')
        np.testing.assert_array_equal(result.saturated, saturated, strict=True)
        np.testing.assert_array_equal(result.calibrated[saturated], calibrated[saturated], strict=True)
        return result

    return launch


@pytest.mark.simulator
def test_eccentric_transport(check):
    packet = _identity(1)
    packet['source_id'] = np.array([2, 0, 2, 1])
    packet['body_id'] = np.array([1, 1, 0, 0])
    packet['force'][0, 2] = (0, 3, 0)
    packet['torque'][0, 2] = (1, 2, 4)
    packet['point'][0, 2] = (3, 0, 1)
    packet['mount_pos'][0, 0] = (1, 0, 0)
    result = check(**packet)
    np.testing.assert_array_equal(result.raw[0, [0, 2]], [[0, 3, 0, -2, 2, 10], [0, 3, 0, -2, 2, 13]])


@pytest.mark.simulator
def test_rotated_mount(check):
    packet = _identity(7)
    packet['xquat'][:] = (.5, .5, .5, .5)
    packet['mount_quat'][:] = (0, 1, 0, 0)
    packet['mount_pos'][:] = (2, 0, 0)
    packet['force'][:] = (3, 4, 5)
    packet['torque'][:] = (1, 2, 3)
    result = check(**packet)
    np.testing.assert_array_equal(result.raw[0, 0], [4, -5, -3, 2, -9, 9])


@pytest.mark.simulator
def test_dynamic_bindings_and_poses(check):
    check(**_packet(11, 1290))


@pytest.mark.simulator
def test_shared_parameters(check):
    from neuron_sim.sensors.models.view_wrench_sensor import kernel as sensor

    packet = _packet(7, 93)
    for name in sensor.BINDING.reads[5:]:
        packet[name] = packet[name][0]
    check(**packet)


@pytest.mark.simulator
def test_cross_calibration(check):
    packet = _identity(7)
    packet['force'][:] = (4, 2, -1)
    packet['torque'][:] = (3, -4, 5)
    packet['zero'][:] = (1, -1, 2, 1, 0, 2)
    packet['matrix'][..., 0, 4] = 2
    packet['matrix'][..., 5, 1] = 3
    result = check(**packet)
    np.testing.assert_array_equal(result.calibrated[-1, 2], [-5, 3, -3, 2, -4, 12])


@pytest.mark.simulator
def test_range_switch_and_strict_endpoints(check):
    packet = _identity(17)
    packet['force'][:] = (-3, 4, 0)
    packet['bounds'][::2] = (-2, 3)
    packet['bounds'][-1, 0, :2] = (-3, 4)
    result = check(**packet)
    np.testing.assert_array_equal(result.saturated[:, 1, 0], np.arange(17) % 2 == 0)
    assert not result.saturated[-1, 0].any()
    np.testing.assert_array_equal(result.calibrated[-1, 0, :2], [-3, 4])


@pytest.mark.simulator
def test_tail_and_reordered_environments(check):
    packet = _packet(129, 1291)
    order = np.random.default_rng(3).permutation(129)
    check(**{name: value[order] for name, value in packet.items()})


@pytest.mark.simulator
def test_fault_isolation(check):
    packet = _packet(7, 941)
    packet['source_id'][2] = (1, 2, 0, 1)
    packet['force'][2, 1] = np.nan
    packet['body_id'][4] = 1
    packet['xquat'][4, 0] = np.nan
    result = check(**packet)
    bad = np.zeros((7, 4), bool)
    bad[2, [0, 3]] = True
    assert np.isnan(result.calibrated[bad]).all()
    assert np.isfinite(result.calibrated[~bad]).all()


@pytest.mark.simulator
def test_zero_force_couple(check):
    packet = {name: value[:, :1] for name, value in _packet(5, 341).items()}
    packet['source_id'].fill(0)
    packet['body_id'].fill(0)
    packet['force'].fill(0)
    packet['torque'][0] = 0
    result = check(**packet)
    assert not result.raw[0].any() and not result.raw[..., :3].any()
