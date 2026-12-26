"""Closed forms and per-environment MuJoCo C references for IMU deltas.

Exercise the same raw IMU blocks in both instruction simulators.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.sensors.models.view_imu_preintegration.reference import view_imu_preintegration as integrate
from neuron_sim.sensors.models.view_imu_preintegration.reference import view_imu_preintegration as reference
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    bound = 16 * np.finfo(dtype).eps * (np.abs(reference) + 1)
    ratio = np.abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


def _reference(edges, gyro, accel, gyro_bias, accel_bias):
    quat = np.array([1., 0., 0., 0.])
    vel = np.zeros(3)
    pos = np.zeros(3)
    force = np.empty(3)
    elapsed = 0.
    for step, dt in enumerate(np.diff(edges.astype(float))):
        mujoco.mju_rotVecQuat(force, accel[step].astype(float) - accel_bias, quat)
        pos += dt * vel + 0.5 * dt**2 * force
        vel += dt * force
        mujoco.mju_quatIntegrate(quat, gyro[step].astype(float) - gyro_bias, dt)
        elapsed += dt
    return quat, vel, pos, elapsed


@pytest.mark.parametrize('force', [(0, 0, 0), (0, 0, 9.81), (1, -3, 2)])
def test_constant_specific_force(dtype, force):
    time = np.array([[5, 5.25, 6, 6.125, 7]], dtype)
    accel = np.tile(np.array(force, dtype), (1, 4, 1))
    result = integrate(time, np.zeros_like(accel), accel)
    np.testing.assert_array_equal(result.quat, [[1, 0, 0, 0]])
    _reference_check(result.vel, 2 * np.array([force]), dtype)
    _reference_check(result.pos, 2 * np.array([force]), dtype)
    _reference_check(result.elapsed, [2], dtype)


def test_constant_turn(dtype):
    gyro = np.zeros((1, 4, 3), dtype)
    gyro[..., 1] = -2
    result = integrate(np.array([[0, .125, .75, 1, 2]], dtype), gyro, np.zeros_like(gyro))
    _reference_check(result.quat, [[np.cos(2), 0, -np.sin(2), 0]], dtype)
    np.testing.assert_array_equal(result.vel, 0)
    np.testing.assert_array_equal(result.pos, 0)


def test_order_and_left_frame(dtype):
    gyro = np.array([[[np.pi / 2, 0, 0], [0, np.pi / 4, 0], [0, 0, 0]]], dtype)
    accel = np.array([[[0, 1, 0], [0, 1, 0], [0, 0, 2]]], dtype)
    result = integrate(np.array([[0, 1, 3, 3.5]], dtype), gyro, accel)
    _reference_check(result.quat, [[.5, .5, .5, .5]], dtype)
    _reference_check(result.vel, [[1, 1, 2]], dtype)
    _reference_check(result.pos, [[.25, 3, 3]], dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_prefix_and_continuation(dtype, nenv):
    rng = np.random.default_rng(30)
    time = np.cumsum(rng.uniform(.01, .4, (nenv, 10)), axis=1).astype(dtype)
    gyro, accel = rng.normal(size=(2, nenv, 9, 3)).astype(dtype)
    gyro_bias, accel_bias = rng.uniform(-.2, .2, (2, nenv, 3)).astype(dtype)
    length = 9 - np.arange(nenv) % 10
    for row, count in enumerate(length):
        time[row, count + 1:] = np.nan
        gyro[row, count:] = np.inf
        accel[row, count:] = np.nan
    for array in (time, gyro, accel, gyro_bias, accel_bias, length):
        array.flags.writeable = False
    biases = dict(gyro_bias=gyro_bias, accel_bias=accel_bias)
    result = integrate(time, gyro, accel, length=length, **biases)
    refs = [_reference(time[row, :count + 1], gyro[row], accel[row], gyro_bias[row], accel_bias[row])
            for row, count in enumerate(length)]
    for field, expected in zip(result, zip(*refs, strict=True), strict=True):
        _reference_check(field, expected, dtype)

    first = integrate(time[:, :5], gyro[:, :4], accel[:, :4], length=np.minimum(length, 4), **biases)
    for field in first:
        field.flags.writeable = False
    last = integrate(time[:, 4:], gyro[:, 4:], accel[:, 4:], first, length=np.maximum(length - 4, 0), **biases)
    for field, whole in zip(last, result, strict=True):
        np.testing.assert_array_equal(field, whole, strict=True)


def test_reset_before_prefix(dtype):
    time = np.tile(np.array([0, 1], dtype), (4, 1))
    gyro = np.tile(np.array([0, 0, np.pi / 2], dtype), (4, 1, 1))
    accel = np.tile(np.array([2, 0, 0], dtype), (4, 1, 1))
    first = integrate(time, gyro, accel)
    last = integrate(time + 1, gyro, accel, first, reset=[True, False, True, False], length=[0, 0, 1, 1])
    for field, previous in zip(last, first, strict=True):
        np.testing.assert_array_equal(field[1:3], previous[1:3])
    np.testing.assert_array_equal(last.quat[0], [1, 0, 0, 0])
    _reference_check(last.quat[3], [0, 0, 0, 1], dtype)
    _reference_check(last.vel, [[0, 0, 0], [2, 0, 0], [2, 0, 0], [2, 2, 0]], dtype)
    _reference_check(last.pos, [[0, 0, 0], [1, 0, 0], [1, 0, 0], [3, 1, 0]], dtype)
    np.testing.assert_array_equal(last.elapsed, [0, 1, 1, 2])


def test_empty_block_and_bias_cancellation(dtype):
    gyro = np.array([[[.25, -1, .125]]], dtype)
    accel = -gyro
    state = integrate(np.array([[0, 1]], dtype), gyro, accel, gyro_bias=gyro[:, 0], accel_bias=accel[:, 0])
    result = integrate(np.array([[1]], dtype), gyro[:, :0], accel[:, :0], state)
    np.testing.assert_array_equal(result.quat, [[1, 0, 0, 0]])
    np.testing.assert_array_equal(result.vel, 0)
    np.testing.assert_array_equal(result.pos, 0)
    np.testing.assert_array_equal(result.elapsed, [1])


@pytest.mark.parametrize('end', [0, -1, np.nan, np.inf])
def test_bad_valid_time(dtype, end):
    zeros = np.zeros((1, 1, 3), dtype)
    with pytest.raises(ValueError, match='time edges'):
        integrate(np.array([[0, end]], dtype), zeros, zeros)


def test_invalid_prefix_and_reading(dtype):
    time = np.array([[0, 1]], dtype)
    gyro = np.zeros((1, 1, 3), dtype)
    for length in ([-1], [2], [0.5]):
        with pytest.raises(ValueError, match='length'):
            integrate(time, gyro, gyro, length=length)
    with pytest.raises(ValueError, match='finite'):
        integrate(time, gyro, np.full_like(gyro, np.nan))


def _kernel_check(actual, expected):
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        error = np.abs(got.astype(float) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(want.astype(float))))
        assert ratio.max() <= 1, name


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.view_imu_preintegration.kernel import view_imu_preintegration as integrate
    from tests.support import kernel_contract_checks as _testing

    launches = 0

    def compiled(kernel, *args):
        nonlocal launches
        folder = tmp_path / str(launches)
        folder.mkdir()
        launches += 1
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            outputs, seconds, counts = compile_program(kernel, args, folder)
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert counts['ACTIVATE'] and counts['TENSOR_TENSOR']
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    def forbidden(*args):
        raise AssertionError('unexpected simulator fallback')

    if request.param == 'trn2':
        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', forbidden)

    def execute(time, gyro, accel, previous=(None, None), G=1, **kwargs):
        for array in (time, gyro, accel, *(previous[0] or ()), *kwargs.values()):
            array.flags.writeable = False
        args = time, gyro, accel, previous[0]
        if request.param == 'nki':
            with _testing.simulator_only():
                actual = integrate(*args, G=G, **kwargs)
        else:
            start = launches
            actual = integrate(*args, G=G, launch=compiled, **kwargs)
            assert launches - start == (len(time) + 128 * G - 1) // (128 * G)
        expected = reference(time, gyro, accel, previous[1], **kwargs)
        _kernel_check(actual, expected)
        return actual, expected

    return execute


def _samples(nenv, steps):
    rng = np.random.default_rng(130)
    time = rng.uniform(.01, .35, (nenv, steps + 1)).cumsum(axis=1).astype(np.float32)
    gyro, accel = rng.normal(size=(2, nenv, steps, 3)).astype(np.float32)
    return time, gyro, accel


@pytest.mark.simulator
@pytest.mark.parametrize('turn,force', [(0, 0), (0, 9.81), (-2, 0)])
def test_constant(run, turn, force):
    time = np.array([[5, 5.25, 6, 7]], np.float32)
    gyro = np.zeros((1, 3, 3), np.float32)
    accel = np.zeros_like(gyro)
    gyro[..., 1] = turn
    accel[..., 2] = force
    actual, _ = run(time, gyro, accel)
    np.testing.assert_array_equal(actual.elapsed, [2])
    if not force:
        np.testing.assert_array_equal(actual.pos, 0)
        np.testing.assert_array_equal(actual.vel, 0)


@pytest.mark.simulator
def test_noncommuting_order(run):
    time = np.tile(np.array([0, 1, 2], np.float32), (2, 1))
    gyro = np.array([[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0]]], np.float32) * (np.pi / 2)
    accel = np.zeros_like(gyro)
    accel[..., 2] = 1
    actual, _ = run(time, gyro, accel)
    assert actual.quat[0, 3] > 0 > actual.quat[1, 3]
    assert actual.vel[0, 1] < 0 < actual.vel[1, 0]


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,groups', [(7, 1), (129, 1), (129, 2)])
def test_dynamic_prefix_and_bias(run, nenv, groups):
    time, gyro, accel = _samples(nenv, 4)
    lengths = 4 - np.arange(nenv) % 5
    for row, count in enumerate(lengths):
        time[row, count + 1:] = np.nan
        gyro[row, count:] = np.inf
        accel[row, count:] = np.nan
    biases = np.random.default_rng(31).uniform(-.4, .4, (2, nenv, 3)).astype(np.float32)
    actual, expected = run(time, gyro, accel, length=lengths, gyro_bias=biases[0], accel_bias=biases[1], G=groups)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got[lengths == 0].view('u4'), want[lengths == 0].view('u4'))


@pytest.mark.simulator
def test_continuation_and_local_reset(run):
    time, gyro, accel = _samples(7, 6)
    first = run(time[:, :4], gyro[:, :3], accel[:, :3])
    reset = np.array([False, True, False, True, False, False, False])
    length = np.array([0, 0, 3, 3, 1, 2, 3])
    actual, expected = run(time[:, 3:], gyro[:, 3:], accel[:, 3:], first, reset=reset, length=length)
    whole = reference(time, gyro, accel, length=3 + length)
    for got, prior, want, continuous in zip(actual, first[0], expected, whole, strict=True):
        np.testing.assert_array_equal(got[0].view('u4'), prior[0].view('u4'))
        np.testing.assert_array_equal(got[1].view('u4'), want[1].view('u4'))
        np.testing.assert_array_equal(want[~reset], continuous[~reset])


@pytest.mark.simulator
@pytest.mark.parametrize('invalid', ['time', 'gyro', 'accel'])
def test_invalid_prefix_survives_padding(run, invalid):
    time, gyro, accel = _samples(7, 2)
    if invalid == 'time':
        time[3, 1] = time[3, 0]
    elif invalid == 'gyro':
        gyro[3, 0, 2] = np.nan
    else:
        accel[3, 0, 0] = np.inf
    gyro[:, 1] = np.nan
    with pytest.raises(ValueError, match='active prefix'):
        run(time, gyro, accel, length=np.ones(7, np.int32))
