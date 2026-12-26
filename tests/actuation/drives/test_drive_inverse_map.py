"""Scalar interval enumeration and exact drive calibration examples.

Exercise the same resident inverse map on both CPU simulation levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_inverse_map import reference as drive_inverse_map
from neuron_sim.actuation.drives.drive_inverse_map import reference as numpy_ref
from tests.support import compiled


def _reference_single(dtype, curve, goal, previous, **limits):
    return drive_inverse_map.run(
        np.zeros((1, 1), dtype), np.array([[goal]], dtype), np.array([[previous]], dtype),
        np.array([[0, 1]], dtype), np.arange(len(curve), dtype=dtype)[None],
        np.array([[curve, curve]], dtype), **limits)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('curve,goal,previous,ctrl,force', [
    ([-4, 0, 2], -1, 2, 0.75, -1),
    ([4, 2, -2], 1, 0, 1.25, 1),
    ([4, 2, -2], 7, 1, 0, 4),
    ([4, 2, -2], -2, 0, 2, -2),
    ([0, 4, 0, 4], 4, 2.75, 3, 4),
    ([0, 4, 0, 4], 2, 1, 0.5, 2),
    ([0, 4, 0, 4], 6, 2.75, 3, 4),
    ([0, 4, 0, 3], 6, 3, 1, 4),
    ([0, -4, 1], -5, 2, 1, -4),
    ([0, 3, 3, 0], 3, 1.25, 1.25, 3),
    ([0, 3, 3, 0], 3, 2.5, 2, 3),
    ([0, 3, 3, 0], 5, 0, 1, 3),
    ([2, 2, 2], -3, 1.75, 1.75, 2),
])
def test_exact_inverse(dtype, curve, goal, previous, ctrl, force):
    result = _reference_single(dtype, curve, goal, previous)
    np.testing.assert_array_equal(result, np.array([ctrl, force, goal - force])[:, None, None])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_branch_history(dtype):
    previous = 2.75
    for goal, expected in [(2, 2.5), (1, 2.25), (0, 2), (3, 1.25)]:
        result = _reference_single(dtype, [0, 4, 0, 4], goal, previous)
        assert result.ctrl.item() == expected
        assert result.actuator_force.item() == goal
        previous = result.ctrl.item()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_gap_and_slew(dtype):
    for rise, expected in [(0, 0.75), (2, 1), (5, 2), (7, 2.5)]:
        result = _reference_single(dtype, [0, 2, 6, 8], 7, 0.75, valid=[True, False, True], dt=0.25, rise=rise)
        assert result.ctrl.item() == expected
        force = 2 * expected + (2 if expected >= 2 else 0)
        assert result.actuator_force.item() == force
        assert result.residual.item() == 7 - force


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reachable_alternative(dtype):
    result = _reference_single(dtype, [0, 4, 0], 2, 0.75, fall=0, rise=1)
    assert result.ctrl.item() == 1.5
    assert result.residual.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_step(dtype):
    result = _reference_single(dtype, [0, 4, -4], -3, 0.75, dt=0, rise=5, fall=2)
    np.testing.assert_array_equal(result, np.array([0.75, 3, -6])[:, None, None])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_interpolated_plateau(dtype):
    result = drive_inverse_map.run(
        np.array([[1]], dtype), np.array([[2]], dtype), np.array([[-0.75]], dtype),
        np.array([[-1, 3]], dtype), np.array([[-2, 1, 2]], dtype),
        np.array([[[0, 4, 8], [4, 0, 2]]], dtype))
    np.testing.assert_array_equal(result, np.array([-0.75, 2, 0])[:, None, None])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_slew_reversal(dtype):
    previous = 0
    for goal, ctrl, force in [(8, 1.5, 5), (0, 1, 2), (0, 0.5, 1), (8, 2, 8)]:
        result = _reference_single(dtype, [0, 2, 8], goal, previous, dt=0.25, rise=6, fall=2)
        np.testing.assert_array_equal(result, np.array([ctrl, force, goal - force])[:, None, None])
        previous = result.ctrl.item()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_speed_crossing(dtype):
    velocity = np.array([[-5, -2, -1, 0, 1, 2, 5]], dtype).T
    result = drive_inverse_map.run(
        velocity, np.full_like(velocity, 2), np.zeros_like(velocity), np.array([[-2, 0, 2]], dtype),
        np.array([[0, 4]], dtype), np.array([[[0, 4], [0, 12], [0, 20]]], dtype))
    np.testing.assert_array_equal(result.ctrl[:, 0], np.array([2, 2, 1, 2/3, 0.5, 0.4, 0.4], dtype))


def _enumerate(velocity, goal, previous, speed, command, torque, valid, rise, fall, dt):
    curve = [np.interp(velocity, speed, column) for column in torque.T]
    choices = []
    for index, enabled in enumerate(valid):
        low = max(command[index], previous - dt * fall)
        high = min(command[index + 1], previous + dt * rise)
        if not enabled or low > high:
            continue
        for point in (low, high, previous):
            if low <= point <= high:
                choices.append((abs(np.interp(point, command, curve) - goal), abs(point - previous), point))
        delta = curve[index + 1] - curve[index]
        if delta:
            root = command[index] + (goal - curve[index]) * (command[index + 1] - command[index]) / delta
            if low <= root <= high:
                choices.append((0, abs(root - previous), root))
    ctrl = min(choices)[2]
    force = np.interp(ctrl, command, curve)
    return ctrl, force, goal - force


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_enumeration(dtype, nenv):
    rng = np.random.default_rng(88)
    shape = (nenv, 3)
    speed = np.array([[-2, 0, 4], [-4, 0, 2], [0, 2, 6]], dtype)
    command = np.array([[-3, -1, 0, 1, 3], [-2, -1, 1, 2, 4], [-4, -2, 0, 1, 2]], dtype)
    torque = rng.integers(-6, 7, (3, 3, 5)).astype(dtype)
    torque[2, :, 2] = torque[2, :, 1]
    valid = np.array([[True, True, True, True], [True, False, True, True], [True, True, True, False]])
    velocity = rng.integers(-20, 30, shape).astype(dtype) / 4
    goal = rng.uniform(-7, 7, shape).astype(dtype)
    previous = rng.uniform([-3, 1, -4], [3, 4, 1], shape).astype(dtype)
    rise = np.array([6, 4, 3], dtype)
    fall = rng.integers(0, 12, shape).astype(dtype) / 2
    result = drive_inverse_map.run(velocity, goal, previous, speed, command, torque,
                                   valid=valid, rise=rise, fall=fall, dt=0.5)
    reference = np.empty((3, *shape))
    for row, motor in np.ndindex(shape):
        reference[:, row, motor] = _enumerate(
            float(velocity[row, motor]), float(goal[row, motor]), float(previous[row, motor]),
            speed[motor].astype(float), command[motor].astype(float), torque[motor].astype(float), valid[motor],
            float(rise[motor]), float(fall[row, motor]), 0.5)
    for field in result:
        assert field.shape == shape and field.dtype == dtype
    scale = np.abs(reference)
    scale[2] = np.abs(goal.astype(float)) + np.abs(reference[1])
    ratio = np.abs(np.asarray(result) - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert ratio.max() <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,value', [
    ('speed', [[1, 1]]), ('speed', [[1, 0]]), ('speed', [[0]]), ('speed', [[0, np.inf]]),
    ('command', [[0, 0]]), ('command', [[1, 0]]), ('command', [[0]]), ('command', [[np.nan, 1]]),
    ('torque', [[[1, 2]]]), ('torque', [[[1, 2], [3, np.nan]]]), ('torque', [[1, 2], [3, 4]]),
    ('previous', [[2]]), ('actuator_velocity', [[np.inf]]), ('target', [[np.nan]]), ('target', [1]),
    ('rise', -1), ('fall', np.inf), ('dt', -1), ('dt', [1]),
])
def test_invalid_inputs(dtype, field, value):
    data = dict(actuator_velocity=[[0]], target=[[1]], previous=[[0]], speed=[[0, 1]],
                command=[[0, 1]], torque=[[[0, 1], [1, 2]]])
    data[field] = value
    with pytest.raises(ValueError):
        drive_inverse_map.run(**{key: np.array(item, dtype) for key, item in data.items()})


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('valid', [[False, False], [True, False], [1, 1], [True, False, True]])
def test_invalid_intervals(dtype, valid):
    with pytest.raises(ValueError):
        _reference_single(dtype, [0, 1, 2], 1, 1.5, valid=valid)


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path):
    from neuron_sim.actuation.drives.drive_inverse_map import kernel as drive

    if request.param == 'trn2':
        compiler = compiled.fresh()
    serial = 0

    def run(kernel, data, reference=None):
        nonlocal serial
        inputs = drive.bind(**data)
        batches = []
        for args in kernel.batches(inputs):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(serial)
                serial += 1
                folder.mkdir()
                neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
            batches.append([output.reshape(128 * kernel.G, -1) for output in outputs])
        actual = [np.concatenate(parts)[:inputs.nenv] for parts in zip(*batches, strict=True)]
        expected = numpy_ref.run(**(data if reference is None else reference))
        for name, result, want in zip(kernel.writes, actual, expected, strict=True):
            assert result.shape == want.shape and result.dtype == want.dtype == np.float32
            scale = np.abs(want.astype(float))
            if name == 'residual':
                scale = np.abs(data['target'].astype(float)) + np.abs(expected.actuator_force.astype(float))
            error = np.abs(result.astype(float) - want)
            ratio = error / (16 * float(np.finfo(np.float32).eps) * (scale + 1))
            worst = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio.max() <= 1, (name, worst, result[worst], want[worst])
        return actual, expected

    return run


def _kernel_single(curve, previous, target, **limits):
    history = np.asarray(previous, np.float32).reshape(-1, 1)
    return dict(previous=history, actuator_velocity=np.zeros_like(history),
                target=np.broadcast_to(np.asarray(target, np.float32).reshape(-1, 1), history.shape),
                speed=np.array([[-1, 3]], np.float32), command=np.arange(len(curve), dtype=np.float32)[None],
                torque=np.array([[curve, curve]], np.float32), **limits)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('data,ctrl,force', [
    (_kernel_single([0, 4, 0, 4], [2.75, 1, 1.75, 2], 2), [2.5, .5, 1.5, 1.5], [2]*4),
    (_kernel_single([0, 3, 3, 0], [1.25, 2.5, 0], [3, 3, 5]), [1.25, 2, 1], [3]*3),
    (_kernel_single([0, 4, -2, 3], [3, 0], [8, -5]), [1, 2], [4, -2]),
    (_kernel_single([0, 1, 5, 6], [0, 3, 1], 3, valid=[True, False, True]), [1, 2, 1], [1, 5, 1]),
    (_kernel_single([0, 4, -4], .75, -3, dt=0, rise=5, fall=2), [.75], [3]),
], ids=['history_and_tie', 'plateau', 'unreachable', 'disabled', 'zero_step'])
def test_exact(launch, data, ctrl, force):
    from neuron_sim.actuation.drives.drive_inverse_map import kernel as drive

    kernel = drive.build(nu=1, ns=2, nc=data['command'].shape[1])
    actual, _ = launch(kernel, data)
    np.testing.assert_array_equal(actual[0][:, 0], ctrl)
    np.testing.assert_array_equal(actual[1][:, 0], force)


@pytest.mark.simulator
@pytest.mark.compiled
def test_replace_table(launch):
    from neuron_sim.actuation.drives.drive_inverse_map import kernel as drive

    kernel = drive.build(nu=1, ns=2, nc=3)
    data = _kernel_single([0, 4, 8], -.75, 2)
    data['command'] = np.array([[-2, 1, 2]], np.float32)
    data['actuator_velocity'][:] = 1
    actual, _ = launch(kernel, data)
    np.testing.assert_array_equal(actual[0], [[-.5]])
    data['torque'][0, 1] = [4, 0, 2]
    actual, _ = launch(kernel, data)
    np.testing.assert_array_equal(actual[0], [[-.75]])
    data['speed'][0] = [1, 5]
    data['command'][0] = [-1, 2, 3]
    actual, _ = launch(kernel, data)
    np.testing.assert_array_equal(actual[0], [[.5]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_reversal(launch):
    from neuron_sim.actuation.drives.drive_inverse_map import kernel as drive

    kernel = drive.build(nu=1, ns=2, nc=3)
    data = _kernel_single([0, 2, 8], 0, 8, dt=.25, rise=6, fall=2)
    reference = data.copy()
    for goal, ctrl, force in [(8, 1.5, 5), (0, 1, 2), (0, .5, 1), (8, 2, 8)]:
        data['target'] = reference['target'] = np.array([[goal]], np.float32)
        actual, expected = launch(kernel, data, reference)
        np.testing.assert_array_equal(actual[0], [[ctrl]])
        np.testing.assert_array_equal(actual[1], [[force]])
        data['previous'], reference['previous'] = actual[0], expected.ctrl


@pytest.mark.simulator
@pytest.mark.compiled
def test_signed_speed(launch):
    from neuron_sim.actuation.drives.drive_inverse_map import kernel as drive

    data = _kernel_single([0, 4], [0]*7, 2)
    data['actuator_velocity'][:, 0] = [-5, -2, -1, 0, 1, 2, 5]
    data['speed'] = np.array([[-2, 0, 2]], np.float32)
    data['command'] = np.array([[0, 4]], np.float32)
    data['torque'] = np.array([[[0, 4], [0, 12], [0, 20]]], np.float32)
    actual, _ = launch(drive.build(nu=1, ns=3, nc=2), data)
    np.testing.assert_array_equal(actual[0][[0, 1, 2, 4], 0], [2, 2, 1, .5])


@pytest.mark.simulator
@pytest.mark.compiled
def test_tail(launch):
    from neuron_sim.actuation.drives.drive_inverse_map import kernel as drive

    rng = np.random.default_rng(188)
    shape = (129, 3)
    torque = rng.integers(-6, 7, (3, 3, 5)).astype(np.float32)
    torque[2, :, 2] = torque[2, :, 1]
    data = dict(actuator_velocity=rng.integers(-20, 30, shape).astype(np.float32) / 4,
                target=rng.uniform(-7, 7, shape).astype(np.float32),
                previous=rng.uniform([-3, 1, -4], [3, 4, 1], shape).astype(np.float32),
                speed=np.array([[-2, 0, 4], [-4, 0, 2], [0, 2, 6]], np.float32),
                command=np.array([[-3, -1, 0, 1, 3], [-2, -1, 1, 2, 4], [-4, -2, 0, 1, 2]], np.float32),
                torque=torque, valid=np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 0]], bool),
                rise=np.array([6, 4, 3], np.float32), fall=rng.integers(0, 12, shape).astype(np.float32) / 2, dt=.5)
    actual, expected = launch(drive.build(nu=3, ns=3, nc=5), data)
    assert not np.array_equal(actual[0][0], actual[0][-1])
    for index, axis in enumerate(data['command']):
        fixed = np.isin(expected.ctrl[:, index], axis)
        np.testing.assert_array_equal(actual[0][fixed, index], expected.ctrl[fixed, index])


@pytest.mark.simulator
def test_registry_simulator():
    from neuron_sim import ops

    rng = np.random.default_rng(288)
    shape = (129, 3)
    torque = rng.integers(-6, 7, (3, 3, 5)).astype(np.float32)
    data = dict(actuator_velocity=rng.integers(-20, 30, shape).astype(np.float32) / 4,
                target=rng.uniform(-7, 7, shape).astype(np.float32),
                previous=rng.uniform([-3, 1, -4], [3, 4, 1], shape).astype(np.float32),
                speed=np.array([[-2, 0, 4], [-4, 0, 2], [0, 2, 6]], np.float32),
                command=np.array([[-3, -1, 0, 1, 3], [-2, -1, 1, 2, 4], [-4, -2, 0, 1, 2]], np.float32),
                torque=torque, valid=np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 0]], bool),
                rise=np.array([6, 4, 3], np.float32), fall=rng.integers(0, 12, shape).astype(np.float32) / 2, dt=.5)
    actual = ops.run('drive_inverse_map', **data, device='simulator')
    expected = ops.run('drive_inverse_map', **data)
    assert set(actual) == set(expected._fields)
    for name in expected._fields:
        result, want = actual[name], getattr(expected, name)
        assert result.shape == want.shape == shape and result.dtype == np.float32
        scale = np.abs(want.astype(float))
        if name == 'residual':
            scale = np.abs(data['target'].astype(float)) + np.abs(expected.actuator_force.astype(float))
        ratio = np.abs(result.astype(float) - want) / (16 * float(np.finfo(np.float32).eps) * (scale + 1))
        assert ratio.max() <= 1, name
