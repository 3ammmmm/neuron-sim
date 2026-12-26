"""Scalar and analytic checks for signed drive maps, and runtime map addressing in one NKI build and one
scheduled trn2 program.
"""

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_calibration_map import reference as drive_calibration_map
from neuron_sim.actuation.drives.drive_calibration_map import reference as numpy_ref
from tests.render.export.test_render_basis_exchange import compile_replay


def _compare(actual, reference, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == reference.shape
    if scale is None:
        scale = np.abs(reference)
    bound = 16 * np.finfo(dtype).eps * (scale + 1)
    ratio = np.max(np.abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1


def _scalar(speed, request, speeds, commands, table):
    column = [np.interp(speed, speeds, samples) for samples in table.T]
    return np.interp(request, commands, column)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_maps(dtype, nenv):
    rng = np.random.default_rng(47)
    speeds = np.array([[-5, -1, 0, 4], [-4, -2, 1, 6], [-6, 0, 2, 3]], dtype)
    commands = np.array([[-3, -2, 0, 1, 4], [-5, -1, 1, 2, 5], [-4, -1, 0, 3, 6]], dtype)
    torque = rng.uniform(-2, 2, (3, 4, 5)).astype(dtype)
    loss = rng.uniform(0, 5, torque.shape).astype(dtype)
    moment = rng.uniform(-1, 1, (nenv, 4, 3)).astype(dtype)
    qvel = rng.uniform(-5, 5, (nenv, 3)).astype(dtype)
    command = rng.uniform(-7, 7, (nenv, 4)).astype(dtype)
    ids = rng.integers(3, size=command.shape)
    ids[0] = [2, 0, 1, 2]
    valid = rng.random(command.shape) > 0.2
    valid[0] = True
    if nenv > 1:
        valid[1] = False
    moment[~valid] = np.nan
    command[~valid] = np.inf
    ids[~valid] = -1
    inputs = moment, qvel, command, ids, speeds, commands, torque, loss, valid
    originals = [field.copy() for field in inputs]
    result = drive_calibration_map.run(*inputs)
    for field, original in zip(inputs, originals, strict=True):
        np.testing.assert_array_equal(field, original)

    rows = np.where(valid[..., None], moment, 0).astype(float)
    terms = rows * qvel[:, None, :]
    velocity = terms.sum(axis=2)
    force = np.zeros(command.shape)
    power = np.zeros(command.shape)
    for env, drive in zip(*np.nonzero(valid), strict=True):
        index = ids[env, drive]
        query = velocity[env, drive], float(command[env, drive]), speeds[index], commands[index]
        force[env, drive] = _scalar(*query, torque[index])
        power[env, drive] = _scalar(*query, loss[index])
    contributions = rows * force[..., None]
    _compare(result.actuator_velocity, velocity, dtype, np.abs(terms).sum(axis=2))
    _compare(result.actuator_force, force, dtype)
    _compare(result.loss_power, power, dtype)
    _compare(result.qfrc_actuator, contributions.sum(axis=1), dtype, np.abs(contributions).sum(axis=1))
    for field in (result.actuator_velocity, result.actuator_force, result.loss_power):
        np.testing.assert_array_equal(field[~valid], 0)
    np.testing.assert_array_equal(result.qfrc_actuator[~valid.any(axis=1)], 0)


def _surface(speed, command):
    return (0.25 * speed - command + 0.125 * speed * command,
            5 + 0.5 * speed + 0.25 * command - 0.0625 * speed * command)


def _neighbors(axis):
    return np.concatenate((np.nextafter(axis, -np.inf), axis, np.nextafter(axis, np.inf)), axis=None)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bilinear_surface(dtype):
    speeds = np.array([[-4, -1, 0, 5]], dtype)
    commands = np.array([[-3, 0, 2, 4]], dtype)
    torque, loss = _surface(speeds[:, :, None], commands[:, None, :])
    rng = np.random.default_rng(470)
    qvel = rng.uniform(-8, 8, (129, 1)).astype(dtype)
    command = rng.uniform(-6, 6, (129, 2)).astype(dtype)
    qvel[:12, 0] = _neighbors(speeds)
    command[:12, 0] = _neighbors(commands)
    moment = np.broadcast_to(np.array([1, -1], dtype)[None, :, None], (129, 2, 1))
    result = drive_calibration_map.run(moment, qvel, command, [0, 0], speeds, commands, torque, loss)
    velocity = np.column_stack((qvel, -qvel)).astype(float)
    force, power = _surface(np.clip(velocity, -4, 5), np.clip(command.astype(float), -3, 4))
    np.testing.assert_array_equal(result.actuator_velocity, velocity)
    _compare(result.actuator_force, force, dtype)
    _compare(result.loss_power, power, dtype)
    _compare(result.qfrc_actuator, force[:, :1] - force[:, 1:], dtype, np.abs(force).sum(axis=1, keepdims=True))
    np.testing.assert_array_equal(result.actuator_force[4:8, 0], torque[0].diagonal())
    np.testing.assert_array_equal(result.loss_power[4:8, 0], loss[0].diagonal())


def _inputs(dtype):
    return dict(actuator_moment=np.ones((1, 1, 1), dtype), qvel=np.array([[1]], dtype),
                command=np.array([[0]], dtype), map_id=0, speed_axis=np.array([[-2, 4]], dtype),
                command_axis=np.array([[-1, 1, 5]], dtype), torque=np.array([[[-4, 2, 7], [-8, 4, 5]]], dtype),
                loss=np.array([[[0, 2, 1], [2, 4, 8]]], dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['torque', 'loss'])
def test_missing_sample(dtype, field):
    inputs = _inputs(dtype)
    inputs[field][0, 1, 0] = np.nan
    with pytest.raises(ValueError, match='missing'):
        drive_calibration_map.run(**inputs)
    inputs[field][0, 0, 2] = np.nan
    inputs['command'][:] = 1
    result = drive_calibration_map.run(**inputs)
    assert result.actuator_force.item() == 3 and result.loss_power.item() == 3
    for direction in (-np.inf, np.inf):
        inputs['command'][:] = np.nextafter(dtype(1), dtype(direction))
        with pytest.raises(ValueError, match='missing'):
            drive_calibration_map.run(**inputs)
    inputs['qvel'][:] = -8
    inputs['command'][:] = -9
    result = drive_calibration_map.run(**inputs)
    assert result.actuator_velocity.item() == -8
    assert result.actuator_force.item() == -4 and result.loss_power.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled(dtype):
    inputs = _inputs(dtype)
    inputs['map_id'] = 99
    for field in ('actuator_moment', 'command', 'torque', 'loss'):
        inputs[field].fill(np.nan)
    for output in drive_calibration_map.run(**inputs, valid=False):
        np.testing.assert_array_equal(output, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field, value', [
    ('speed_axis', [[1, 1]]), ('command_axis', [[1, 0, 2]]), ('speed_axis', [[-1, np.inf]]),
    ('command_axis', [[-1, np.nan, 2]]), ('loss', [[[-1, 0, 1], [1, 2, 3]]]),
    ('torque', [[[1, 2, 3], [4, 5, np.inf]]]), ('loss', [[[1, 2], [2, 3]]]),
])
def test_invalid_map_even_disabled(dtype, field, value):
    inputs = _inputs(dtype)
    inputs[field] = np.array(value, dtype)
    with pytest.raises(ValueError):
        drive_calibration_map.run(**inputs, valid=False)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('override', [dict(map_id=-1), dict(map_id=1), dict(map_id=0.5), dict(valid=1)])
def test_invalid_selection(dtype, override):
    with pytest.raises(ValueError):
        drive_calibration_map.run(**(_inputs(dtype) | override))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_swapped_axes(dtype):
    inputs = _inputs(dtype)
    inputs['speed_axis'], inputs['command_axis'] = inputs['command_axis'], inputs['speed_axis']
    with pytest.raises(ValueError):
        drive_calibration_map.run(**inputs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_single_knot(dtype):
    inputs = _inputs(dtype)
    for field in ('speed_axis', 'torque', 'loss'):
        inputs[field] = inputs[field][:, :1]
    with pytest.raises(ValueError):
        drive_calibration_map.run(**inputs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_precision(dtype):
    inputs = _inputs(dtype)
    inputs['loss'] = inputs['loss'].astype(np.float32 if dtype == np.float64 else np.float64)
    with pytest.raises(ValueError):
        drive_calibration_map.run(**inputs)


def _case(nenv):
    rng = np.random.default_rng(147)
    speed_axis = np.array([[-5, -1, 0, 4], [-4, -2, 1, 6], [-6, 0, 2, 3]], np.float32)
    command_axis = np.array([[-3, -2, 0, 1, 4], [-5, -1, 1, 2, 5], [-4, -1, 0, 3, 6]], np.float32)
    shape = (nenv, 4)
    return dict(actuator_moment=rng.uniform(-1, 1, (*shape, 3)).astype(np.float32),
                qvel=rng.uniform(-5, 5, (nenv, 3)).astype(np.float32),
                command=rng.uniform(-7, 7, shape).astype(np.float32),
                map_id=rng.integers(3, size=shape), speed_axis=speed_axis, command_axis=command_axis,
                torque=rng.uniform(-2, 2, (3, 4, 5)).astype(np.float32),
                loss=rng.uniform(0, 5, (3, 4, 5)).astype(np.float32), valid=rng.random(shape) > .2)


def _check(args, batches):
    from neuron_sim.actuation.drives.drive_calibration_map import kernel as device

    expected = numpy_ref.run(**args)
    valid = np.broadcast_to(args['valid'], args['command'].shape)
    moment = np.where(valid[..., None], args['actuator_moment'], 0).astype(float)
    scales = (abs(moment * args['qvel'][:, None, :]).sum(axis=2), abs(expected.actuator_force.astype(float)),
              abs(expected.loss_power.astype(float)), abs(moment * expected.actuator_force[..., None]).sum(axis=1))
    results = []
    fields = zip(*batches, strict=True)
    for name, parts, reference, scale in zip(expected._fields, fields, expected, scales, strict=True):
        actual = np.concatenate(parts).reshape(-1, reference.shape[1])[:len(valid)]
        assert actual.shape == reference.shape
        assert actual.dtype == np.float32
        if name != 'qfrc_actuator':
            np.testing.assert_array_equal(actual[~valid], 0.)
        error = abs(actual.astype(float) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        assert ratio.max() <= 1, name
        results.append(actual)
    return device.CalibrationResult(*results)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def evaluate(request, tmp_path_factory):
    from neuron_sim.actuation.drives.drive_calibration_map import kernel as device

    initial = _case(7)
    spec, data = device.bind(**initial)
    kernel = device.build(spec)
    launch = kernel.simulate_batch
    if request.param == 'trn2':
        first, launch = compile_replay(kernel, data, tmp_path_factory.mktemp('drive'))
        _check(initial, [first])

    def compare(args):
        layout, bound = device.bind(**args)
        assert layout == spec
        return _check(args, [launch(*batch) for batch in kernel.batches(bound)])

    return compare


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_dofs(evaluate, nenv):
    args = _case(nenv)
    args['valid'][-1] = True
    args['map_id'][-1] = [2, 0, 1, 2]
    evaluate(args)


def test_rebind(evaluate):
    args = _case(9)
    before = evaluate(args)
    args['torque'] = 1 - args['torque']
    args['loss'] *= 2
    changed = evaluate(args)
    np.testing.assert_array_equal(before.actuator_velocity, changed.actuator_velocity)
    assert np.any(before.actuator_force != changed.actuator_force)
    assert np.any(before.loss_power != changed.loss_power)
    args['speed_axis'] *= 1.25
    args['command_axis'] -= .75
    moved = evaluate(args)
    assert np.any(moved.actuator_force != changed.actuator_force)
    args['map_id'] = (args['map_id'] + 1) % 3
    assert np.any(evaluate(args).actuator_force != moved.actuator_force)


def test_cross_cells(evaluate):
    args = _case(7)
    args.update(valid=True, map_id=np.array([0, 1, 2, 0]))
    args['actuator_moment'][:] = [1, 0, 0]
    args['qvel'][:, 0] = [-9, -3, -1.5, -.25, .75, 2.5, 9]
    args['command'][:] = np.array([-8, -2.5, -1.5, .25, 1.75, 3.5, 8])[:, None]
    result = evaluate(args)
    np.testing.assert_array_equal(result.actuator_velocity[:, 0], args['qvel'][:, 0])
    for field, table in [(result.actuator_force, args['torque']), (result.loss_power, args['loss'])]:
        np.testing.assert_array_equal(field[0], table[args['map_id'], 0, 0])
        np.testing.assert_array_equal(field[-1], table[args['map_id'], -1, -1])


def test_isolate_bad_maps(evaluate):
    args = _case(129)
    args['valid'][:] = [False, True, False, True]
    args['map_id'][:] = [-17, 1, 2**40, 2]
    args['actuator_moment'][~args['valid']] = np.nan
    args['command'][~args['valid']] = np.inf
    args['torque'][0] = args['loss'][0] = np.nan
    args['valid'][128] = False
    result = evaluate(args)
    np.testing.assert_array_equal(result.qfrc_actuator[-1], 0.)


def test_sparse_grid_lines(evaluate):
    args = _case(4)
    args.update(map_id=0, valid=True)
    args['actuator_moment'][:] = [1, 0, 0]
    args['qvel'][:, 0] = -1
    args['command'][:] = [-9, -2, .5, 8]
    for table in (args['torque'], args['loss']):
        table[0, [0, 2, 3]] = np.nan
    result = evaluate(args)
    np.testing.assert_array_equal(result.actuator_force[:, 1], args['torque'][0, 1, 1])
    np.testing.assert_array_equal(result.loss_power[:, 1], args['loss'][0, 1, 1])
    args['command'][:] = -2
    for table in (args['torque'], args['loss']):
        table[0, 1, [0, 2, 3, 4]] = np.nan
    evaluate(args)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_two_knots(level, tmp_path):
    from neuron_sim.actuation.drives.drive_calibration_map import kernel as device

    args = _case(257)
    args['actuator_moment'] = args['actuator_moment'][:, :2, :1]
    args['qvel'] = args['qvel'][:, :1]
    args['command'] = args['command'][:, :2]
    args['valid'] = args['valid'][:, :2]
    args['map_id'] = args['map_id'][:, :2]
    args['speed_axis'] = args['speed_axis'][:, ::3]
    args['command_axis'] = args['command_axis'][:, ::4]
    for name in ('torque', 'loss'):
        args[name] = args[name][:, ::3, ::4]
    spec, data = device.bind(**args)
    kernel = device.build(spec, G=2)
    launch = kernel.simulate_batch
    if level == 'trn2':
        _, launch = compile_replay(kernel, data, tmp_path)
    _check(args, [launch(*batch) for batch in kernel.batches(data)])


@pytest.mark.simulator
def test_nki_run_errors():
    from neuron_sim.actuation.drives.drive_calibration_map import kernel as device

    args = _case(1)
    args.update(valid=True, map_id=0)
    args['loss'][0] = np.nan
    with pytest.raises(ValueError, match='missing calibration sample'):
        device.run(**args)
    args['map_id'] = 3
    with pytest.raises(ValueError, match='map_id'):
        device.run(**args)
