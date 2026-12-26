"""Closed-form rigid point motion and independent IMU frame checks.

Compare the standalone IMU kernel with the reference before and after compilation.
"""

from dataclasses import replace
from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.sensors.models.imu_specific_force.reference import imu_specific_force
from neuron_sim.sensors.models.imu_specific_force.reference import imu_specific_force as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_inputs(dtype, nenv=1):
    return dict(xquat=np.tile(np.array([1, 0, 0, 0], dtype), (nenv, 2, 1)),
                linear_acc=np.zeros((nenv, 2, 3), dtype), angular_vel=np.zeros((nenv, 2, 3), dtype),
                angular_acc=np.zeros((nenv, 2, 3), dtype), body_ids=np.array([1, 0, 1]),
                mount_pos=np.array([[2, 0, 0], [0, 0, 0], [0, -1, 0]], dtype),
                mount_quat=np.tile(np.array([1, 0, 0, 0], dtype), (3, 1)),
                gravity=np.tile(np.array([0, 0, -10], dtype), (nenv, 1)))


@pytest.mark.parametrize('motion,origin,spin,accel,point,force', [
    ('rest', 0, 0, 0, [0, 0, 0], [0, 0, 10]),
    ('free_fall', -10, 0, 0, [0, 0, -10], [0, 0, 0]),
    ('uniform', 0, 3, 0, [-18, 0, 0], [-18, 0, 10]),
    ('tangential', 1, 0, -4, [0, -8, 1], [0, -8, 11]),
])
def test_motion(dtype, motion, origin, spin, accel, point, force):
    args = _reference_inputs(dtype)
    args['linear_acc'][0, 1, 2] = origin
    args['angular_vel'][0, 1, 2] = spin
    args['angular_acc'][0, 1, 2] = accel
    readings = imu_specific_force(**args, sensor_ids=[0])
    for actual, expected in zip(readings, (point, force, [0, 0, spin], [0, 0, accel]), strict=True):
        np.testing.assert_array_equal(actual, np.array([[expected]], dtype), strict=True)


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(float))
    return matrix.reshape(3, 3)


def _reference(args, rows, slots):
    expected = np.zeros((4, len(rows), len(slots), 3))
    for row, env in enumerate(rows):
        for col, slot in enumerate(slots):
            if not args['active'][env, slot]:
                continue
            body = args['body_ids'][slot]
            rotation = _matrix(args['xquat'][env, body])
            local = _matrix(args['mount_quat'][env, slot]).T @ rotation.T
            arm = rotation @ args['mount_pos'][env, slot].astype(float)
            omega = args['angular_vel'][env, body].astype(float)
            alpha = args['angular_acc'][env, body].astype(float)
            tangential = np.roll(alpha, -1) * np.roll(arm, 1) - np.roll(alpha, 1) * np.roll(arm, -1)
            radial = omega * (omega @ arm) - arm * (omega @ omega)
            point = args['linear_acc'][env, body].astype(float) + radial + tangential
            expected[:, row, col] = point, local @ (point - args['gravity'][env]), local @ omega, local @ alpha
    return expected


@pytest.mark.parametrize('nenv', [7, 129])
def test_batched_mounts(dtype, nenv):
    rng = np.random.default_rng(520)
    args = _reference_inputs(dtype, nenv)
    for name in ('mount_pos', 'mount_quat'):
        args[name] = np.tile(args[name], (nenv, 1, 1))
    for name, array in args.items():
        if name == 'body_ids':
            continue
        array[:] = rng.uniform(-1, 1, array.shape)
        if name.endswith('quat'):
            array /= np.linalg.norm(array, axis=-1, keepdims=True)
        array.flags.writeable = False
    args['active'] = rng.random((nenv, 3)) > 0.2
    rows = rng.permutation(nenv) if nenv == 129 else [5, 0, 5, 2]
    slots = [2, 0, 1, 0]
    actual = np.stack(imu_specific_force(**args, env_ids=rows, sensor_ids=slots))
    expected = _reference(args, rows, slots)
    assert actual.dtype == dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(actual[:, ~args['active'][np.ix_(rows, slots)]], 0)
    ratio = np.abs(actual - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps)
    assert ratio.max() <= 1, ratio.max()


def test_runtime_remount(dtype):
    args = _reference_inputs(dtype)
    args['angular_vel'][0, 1] = [0, 0, 2]
    first = imu_specific_force(**args)
    args['mount_pos'][0] = [0, 1, 0]
    args['mount_quat'][0] = [0.5, 0.5, 0.5, 0.5]
    second = imu_specific_force(**args)
    np.testing.assert_array_equal(first[0][0, 0], [-8, 0, 0])
    np.testing.assert_array_equal(second[0][0, 0], [0, -4, 0])
    np.testing.assert_array_equal(second[1][0, 0], [-4, 10, 0])
    np.testing.assert_array_equal(second[2][0, 0], [0, 2, 0])
    np.testing.assert_array_equal(np.stack(second)[:, :, 1:], np.stack(first)[:, :, 1:])


def test_inactive_and_unselected(dtype):
    args = _reference_inputs(dtype, 2)
    args['body_ids'][1] = -1
    args['mount_quat'][1] = np.nan
    args['mount_pos'][2] = np.inf
    args['gravity'][0] = np.nan
    result = imu_specific_force(**args, active=[True, False, True], env_ids=[1], sensor_ids=[1, 0])
    np.testing.assert_array_equal(np.stack(result)[:, 0, 0], 0)
    np.testing.assert_array_equal(result[1][0, 1], [0, 0, 10])


@pytest.mark.parametrize('nenv,selection,shape', [
    (0, {}, (0, 3, 3)), (2, {'env_ids': []}, (0, 3, 3)), (1, {'sensor_ids': []}, (1, 0, 3)),
])
def test_empty(dtype, nenv, selection, shape):
    for value in imu_specific_force(**_reference_inputs(dtype, nenv), **selection):
        assert value.shape == shape and value.dtype == dtype


@pytest.mark.parametrize('name,value', [
    ('body_ids', [0, 2, 1]), ('body_ids', [-1, 0, 1]), ('body_ids', [0., 1., 1.]),
    ('env_ids', [1]), ('sensor_ids', [-1]), ('sensor_ids', [True]), ('env_ids', [[0]]),
    ('gravity', np.zeros(3)), ('gravity', np.full((1, 3), np.inf)), ('active', [0, 1, 0]),
    ('active', [True]), ('mount_pos', np.zeros((3, 3), np.float32)), ('mount_quat', np.zeros((3, 4))),
    ('xquat', np.ones((1, 2, 4))), ('linear_acc', np.zeros((1, 1, 3))), ('angular_vel', np.full((1, 2, 3), np.nan)),
])
def test_invalid(name, value):
    args = _reference_inputs(np.float64)
    args[name] = value
    with pytest.raises((ValueError, IndexError)):
        imu_specific_force(**args)


def _kernel_inputs(nenv=1):
    return dict(xquat=np.tile(np.array([1, 0, 0, 0], np.float32), (nenv, 2, 1)),
                linear_acc=np.zeros((nenv, 2, 3), np.float32), angular_vel=np.zeros((nenv, 2, 3), np.float32),
                angular_acc=np.zeros((nenv, 2, 3), np.float32), body_ids=np.array([1, 0, 1]),
                mount_pos=np.array([[2, 0, 0], [0, 0, 0], [0, -1, 0]], np.float32),
                mount_quat=np.tile(np.array([1, 0, 0, 0], np.float32), (3, 1)),
                gravity=np.tile(np.array([0, 0, -10], np.float32), (nenv, 1)))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    from neuron_sim.sensors.models.imu_specific_force import kernel as imu

    kernels = {}
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled_support.fresh()
        compile_neff = compiler._compile_bir_to_neff
        runs = count()

        def with_stats(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            program = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
            assert program.target == 'trn2'
            return program

        monkeypatch.setattr(compiler, '_compile_bir_to_neff', with_stats)

    def compiled(kernel, data):
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(runs))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
            compiler.instruction_counts(str(folder))
            assert len(outputs) == 4
            assert all(tile.shape == (128, 1, data.active.shape[1], 3) for tile in outputs)
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        return tuple(np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True))

    def run(inputs):
        data = imu.prepare(**inputs)
        shape = data.active.shape[1], data.motion.shape[1]
        if shape not in kernels:
            kernels[shape] = imu.build(shape)
        kernel = kernels[shape]
        assert kernel.sbuf_peak <= 212984
        if request.param == 'nki':
            result = kernel.simulate(data)
            outputs = tuple(getattr(result, name) for name in kernel.writes)
        else:
            outputs = compiled(kernel, data)
        for name, actual, expected in zip(kernel.writes, outputs, reference(**inputs), strict=True):
            assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
            np.testing.assert_array_equal(actual[~data.active].view(np.uint32), 0)
            target = expected.astype(np.float64)
            error = np.abs(actual - target)
            ratio = error / ((np.abs(target) + 1) * (16 * np.finfo(np.float32).eps))
            assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
        return outputs

    return run


def test_free_fall(check):
    inputs = _kernel_inputs()
    inputs['linear_acc'][:] = inputs['gravity'][:, None]
    point, force, gyro, alpha = check(inputs)
    np.testing.assert_array_equal(point, inputs['linear_acc'][:, inputs['body_ids']])
    np.testing.assert_array_equal([force, gyro, alpha], 0)


def test_multiple_offsets(check):
    inputs = _kernel_inputs()
    inputs['angular_vel'][0, 1, 2] = 3
    inputs['angular_acc'][0, 1, 2] = -4
    point, force, *_ = check(inputs)
    np.testing.assert_array_equal(point[0], [[-18, -8, 0], [0, 0, 0], [-4, 9, 0]])
    np.testing.assert_array_equal(force[0, :, 2], 10)


def test_runtime_reassignment(check):
    inputs = _kernel_inputs(7)
    inputs['angular_vel'][:, 1, 2] = 2
    inputs['linear_acc'][:, 0, 0] = 5
    first = check(inputs)
    inputs['body_ids'][:] = [0, 1, 1]
    inputs['mount_pos'][2] = [0, 1, 0]
    inputs['mount_quat'][2] = [.5, .5, .5, .5]
    inputs['gravity'][:, 0] = np.arange(7)
    second = check(inputs)
    np.testing.assert_array_equal(first[0][:, 0, 0], -8)
    np.testing.assert_array_equal(second[0][:, 0, 0], 5)
    np.testing.assert_array_equal(second[1][:, 2, 2], -np.arange(7))


@pytest.mark.parametrize('nenv', [7, 129])
def test_dynamic_frames_and_selection(check, nenv):
    rng = np.random.default_rng(152)
    inputs = _kernel_inputs(nenv)
    for name in ('mount_pos', 'mount_quat'):
        inputs[name] = np.tile(inputs[name], (nenv, 1, 1))
    for name, array in inputs.items():
        if name != 'body_ids':
            array[:] = rng.uniform(-1, 1, array.shape)
            if name.endswith('quat'):
                array /= np.linalg.norm(array, axis=-1, keepdims=True)
        array.flags.writeable = False
    rows = rng.permutation(nenv) if nenv == 129 else [6, 1, 6, 0]
    inputs.update(active=rng.random((nenv, 3)) > .2, env_ids=rows, sensor_ids=[2, 0, 1, 0])
    inputs['active'][rows[-1]] = True
    for output in check(inputs):
        np.testing.assert_array_equal(output[:, 1], output[:, 3])
        if nenv == 7:
            np.testing.assert_array_equal(output[0], output[2])


def test_inactive_poison(check):
    inputs = _kernel_inputs(7)
    inputs['body_ids'][1] = -1
    inputs['mount_quat'][1] = np.nan
    inputs['xquat'][:, 0] = np.nan
    inputs['gravity'][3] = np.inf
    inputs['active'] = np.tile([True, False, True], (7, 1))
    inputs['active'][3] = False
    inputs['active'][5, 2] = False
    inputs['mount_pos'] = np.tile(inputs['mount_pos'], (7, 1, 1))
    inputs['mount_pos'][5, 2] = np.inf
    outputs = check(inputs)
    np.testing.assert_array_equal(np.stack(outputs)[:, ~inputs['active']], 0)


@pytest.mark.simulator
def test_bad_slots(check):
    from neuron_sim.sensors.models.imu_specific_force import kernel as imu

    inputs = _kernel_inputs(2)
    inputs['gravity'][0] = np.nan
    inputs['body_ids'][2] = 2
    inputs['mount_pos'][1] = np.inf
    inputs.update(env_ids=[1], sensor_ids=[0])
    check(inputs)
    for updates, error in ((dict(sensor_ids=[2]), IndexError), (dict(sensor_ids=[1]), ValueError),
                           (dict(env_ids=[0]), ValueError), (dict(sensor_ids=[-1]), IndexError),
                           (dict(xquat=np.zeros_like(inputs['xquat'])), ValueError)):
        for function in (reference, imu.prepare):
            with pytest.raises(error):
                function(**(inputs | updates))


@pytest.mark.simulator
@pytest.mark.parametrize('selection', [{}, {'env_ids': []}, {'sensor_ids': []}])
def test_nki_public_view(selection):
    from neuron_sim.sensors.models.imu_specific_force import kernel as imu

    inputs = _kernel_inputs(2) | selection
    for actual, expected in zip(imu.imu_specific_force(**inputs), reference(**inputs), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
