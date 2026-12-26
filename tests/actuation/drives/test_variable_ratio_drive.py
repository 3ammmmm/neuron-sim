"""Run changing frames through one physical program per level.

Check both output ports by perturbing the constrained input travel.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.variable_ratio_drive import reference as numpy_ref
from neuron_sim.actuation.drives.variable_ratio_drive import reference as variable_ratio_drive
from tests.support.chip_probe import resources

LIMIT = 16 * np.finfo(np.float32).eps


def _frame(nenv):
    rows = np.arange(nenv, dtype=np.float32)[:, None]

    def repeat(values):
        return np.repeat(np.array([values], np.float32), nenv, axis=0)

    return dict(actuator_length=repeat([1.5, -1, .75]) + rows / 128,
                actuator_moment=repeat([[1, .5], [-.5, 1], [1, -1]]), qvel=repeat([1, .5]) + rows / 256,
                command=repeat([8, -1.37, -9]), previous=repeat([1, 1.5, -.5]), target=repeat([1, 1.5, -.5]),
                dt=.25, rise=[2, 1, 3], fall=[1, 3, 2], lower=-2, upper=2,
                speed=np.array([[0, 1, 3, 6], [0, 2, 4, 8], [0, 1.5, 3, 7]], np.float32),
                drive=np.array([[6, 5, 2, 0], [5, 4, 3, 0], [7, 6, 4, 0]], np.float32),
                brake=np.array([[3, 4, 5, 6], [4, 5, 5, 7], [2, 3, 4, 5]], np.float32),
                drive_efficiency=[.83, .75, .9], regen_efficiency=[.71, .65, .87])


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.actuation.drives.variable_ratio_drive import kernel as drive
    from neuron_sim.runtime import conv as _conv

    program = drive.build(3, 2, 4)
    assert program.writes == numpy_ref.VariableRatioResult._fields
    assert program.reads == tuple(_frame(1))
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    return program


@pytest.fixture(scope='module')
def compiled(kernel, tmp_path_factory):
    from nki import _config

    from neuron_sim.actuation.drives.variable_ratio_drive import kernel as drive
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    report = kernel.compile()
    assert Path(report['neff']).stat().st_size > 0
    folder = tmp_path_factory.mktemp('ratio')
    initial = _frame(7)
    ports, = kernel.batches(drive.prepare(**initial))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiled.compile_trn2(kernel.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
    stats = resources(folder)
    assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    _check(_unpack(outputs, 7), initial, numpy_ref.run(**initial))
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    command = [root / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
               '--dve-root-json', root / 'dve/dve_bin_gen3/dve_info.json']
    files = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(data):
        batches = []
        for index, inputs in enumerate(kernel.batches(data)):
            for name, value in zip(kernel.reads, inputs, strict=True):
                np.save(work / f'{name}.npy', value)
            for path in files:
                path.unlink()
            process = subprocess.run(command, cwd=work, check=True, capture_output=True, text=True, timeout=60)
            assert 'bir_sim_0 finished' in process.stdout + process.stderr
            batches.append(_unpack(map(np.load, files), min(128, data.nenv - 128 * index)))
        return drive.VariableRatioResult(*(np.concatenate(parts) for parts in zip(*batches, strict=True)))

    return replay


def _unpack(outputs, count):
    from neuron_sim.actuation.drives.variable_ratio_drive import kernel as drive

    values = []
    for name, tile in zip(drive.BINDING.writes, outputs, strict=True):
        assert tile.shape == ((128, 1, 1, 2) if name == 'qfrc_actuator' else (128, 1, 3, 1))
        assert tile.dtype == (np.int32 if name == 'saturated' else np.float32)
        if name == 'saturated':
            assert np.isin(tile, [0, 1]).all()
            tile = tile.astype(bool)
        values.append(tile[:count].reshape(count, -1))
    return drive.VariableRatioResult(*values)


def _check(actual, inputs, expected):
    shaft = expected.input_velocity
    command = inputs['command']
    limits = np.empty_like(command)
    for axis, knots in enumerate(inputs['speed']):
        speed = np.abs(shaft[:, axis])
        limits[:, axis] = np.where(shaft[:, axis] * command[:, axis] < 0,
                                   np.interp(speed, knots, inputs['brake'][axis]),
                                   np.interp(speed, knots, inputs['drive'][axis]))
    near = np.count_nonzero(np.abs(np.abs(command) - limits) < LIMIT * (limits + 1))
    assert near <= command.size * .01
    assert not np.shares_memory(actual.history, actual.ratio)
    errors = {}
    for name, result, ref in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == ref.dtype and result.shape == ref.shape
        if name in ('saturated', 'ratio', 'history'):
            np.testing.assert_array_equal(result, ref)
            continue
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[ref == 0], ref[ref == 0])
        scale = np.abs(ref.astype(float))
        if name == 'qfrc_actuator':
            scale = np.abs(inputs['actuator_moment'].astype(float) * expected.actuator_force[..., None]).sum(axis=1)
        elif name == 'loss_power':
            power = expected.shaft_power.astype(float)
            scale = np.abs(power) + np.abs(power - ref)
        errors[name] = float(np.max(np.abs(result.astype(float) - ref) / (LIMIT * (1 + scale))))
    worst = max(errors, key=errors.get)
    assert errors[worst] <= 1, errors


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [('fixed', 1), ('reverse', 7), ('stationary', 7), ('bounds', 7),
                                           ('freeze', 1), ('opposing', 1), ('overspeed', 7), ('frames', 129),
                                           ('fractional', 7), ('zero_command', 7), ('knots', 1), ('transport', 129)])
def test_drive(level, case, nenv, kernel, request):
    import nki

    from neuron_sim.actuation.drives.variable_ratio_drive import kernel as drive

    replay = request.getfixturevalue('compiled') if level == 'trn2' else None
    inputs = _frame(nenv)
    if case == 'reverse':
        inputs['qvel'] *= -2
    elif case == 'stationary':
        inputs['qvel'].fill(0)
        inputs['target'][:] = [1.25, 1, .25]
    elif case == 'bounds':
        inputs['previous'][:] = [1.875, -1.75, -.25]
        inputs['target'][:] = [9, -9, 2]
    elif case == 'freeze':
        inputs['target'].fill(-5)
        inputs['dt'] = 0
    elif case == 'opposing':
        inputs['target'][0, 0] = 0
        inputs['actuator_length'][0, 0] = .9375
    elif case == 'overspeed':
        inputs['qvel'] *= 40
    elif case == 'fractional':
        inputs['dt'] = .13
        inputs['target'][:] = [1.1, -.6, .2]
    elif case == 'zero_command':
        inputs['command'].fill(0)
    elif case == 'knots':
        inputs['qvel'][:] = [1, 0]
        inputs['actuator_moment'][0, :, 0] = [3, -4, 3]
    elif case == 'transport':
        inputs['actuator_moment'][:, 1, 0] += np.arange(nenv, dtype=np.float32) / 64
        inputs['target'][:] = [-1, 2, 1]
        inputs['target'][:, 0] += np.arange(nenv, dtype=np.float32) / 48
        inputs['rise'] = np.broadcast_to(inputs['rise'], (nenv, 3)).copy()
        inputs['rise'][::3, 2] = 0
    original = inputs['previous'].copy()
    reference_history = original.copy()
    for frame in range(4 if case == 'frames' else 1):
        if case == 'frames':
            inputs['target'][:] = ([3, -4, 2], [-3, -1, -.75], [1, 2, 0], [0, -2, 3])[frame]
            inputs['actuator_length'] += .125 * (frame + 1)
            if frame == 2:
                inputs['previous'][::4] = original[::4]
                reference_history[::4] = original[::4]
        expected = numpy_ref.run(**(inputs | {'previous': reference_history}))
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('reference fallback')):
            data = drive.prepare(**inputs)
            if replay is None:
                with patch.object(nki, 'simulate', wraps=nki.simulate) as launch:
                    result = kernel.simulate(data)
                assert launch.call_count == (nenv + 127) // 128
                actual = drive.VariableRatioResult(*(getattr(result, name) for name in kernel.writes))
            else:
                actual = replay(data)
        _check(actual, inputs, expected)
        inputs['previous'] = actual.history.copy()
        reference_history = expected.history.copy()


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1, nu=1, nv=1):
    data = np.ones((nenv, nu), dtype)
    return dict(actuator_length=data * 2, actuator_moment=np.ones((nenv, nu, nv), dtype),
                qvel=np.ones((nenv, nv), dtype), command=data * 7, previous=data, target=data.copy(),
                dt=0.25, rise=2, fall=1, lower=-3, upper=3, drive_efficiency=0.75, regen_efficiency=0.5,
                speed=np.tile(np.array([0, 2, 6], dtype), (nu, 1)),
                drive=np.tile(np.array([6, 4, 0], dtype), (nu, 1)),
                brake=np.tile(np.array([3, 4, 5], dtype), (nu, 1)))


def test_stationary_load(dtype):
    args = _case(dtype)
    args['qvel'].fill(0)
    args['target'].fill(3)
    result = variable_ratio_drive.run(**args)
    assert result.ratio.item() == 1.5
    assert result.input_velocity.item() == 4
    assert result.motor_torque.item() == 2
    assert result.load_power.item() == 0
    assert result.adjustment_force.item() == 3
    assert result.adjustment_power.item() == 6
    assert result.adjustment_work.item() == 1.5
    assert result.shaft_power.item() == 8
    assert result.loss_power.item() == 2
    assert result.shaft_power.item() != (result.load_power + result.loss_power).item()


@pytest.mark.parametrize(('ratio', 'velocity', 'torque', 'force', 'loss'), [
    (2, 1, 4, 6, 2), (-2, 1, 4, -16, 8), (-2, -1, 4, -6, 2),
    (1, 8, 0, 0, 0), (1, -8, 5, 10, 40), (0, 2, 6, 0, 0), (2, 0, 6, 12, 0),
])
def test_fixed_ratio(dtype, ratio, velocity, torque, force, loss):
    args = _case(dtype)
    args['previous'].fill(ratio)
    args['target'].fill(ratio)
    args['qvel'].fill(velocity)
    result = variable_ratio_drive.run(**args)
    assert result.motor_torque.item() == torque
    assert result.qfrc_actuator.item() == force
    assert result.load_power.item() == force * velocity
    assert result.loss_power.item() == loss
    assert result.adjustment_power.item() == result.adjustment_work.item() == 0
    assert result.saturated.item()


def test_opposing_ports(dtype):
    args = _case(dtype, 2)
    args['target'].fill(0)
    args['actuator_length'][:, 0] = [0.75, 2.75]
    result = variable_ratio_drive.run(**args)
    np.testing.assert_array_equal(result.input_velocity[:, 0], [0, -2])
    np.testing.assert_array_equal(result.motor_torque[:, 0], [6, 4])
    np.testing.assert_array_equal(result.load_power[:, 0], [4.5, 6])
    np.testing.assert_array_equal(result.adjustment_power[:, 0], [-4.5, -22])
    np.testing.assert_array_equal(result.loss_power[:, 0], [0, 8])


def test_stop_at_bounds_and_cross_zero(dtype):
    args = _case(dtype, 1, 3)
    args['previous'][:] = [2.875, -2.875, -0.25]
    args['target'][:] = [8, -8, 1]
    result = variable_ratio_drive.run(**args)
    np.testing.assert_array_equal(result.history, [[3, -3, 0.25]])
    np.testing.assert_array_equal(result.ratio_rate, [[0.5, -0.5, 2]])
    args['previous'] = result.history
    held = variable_ratio_drive.run(**args)
    np.testing.assert_array_equal(held.ratio_rate, [[0, 0, 2]])
    np.testing.assert_array_equal(held.adjustment_work[:, :2], 0)


def test_partial_restore(dtype):
    args = _case(dtype, 3)
    args['target'].fill(8)
    first = variable_ratio_drive.run(**args)
    assert not np.shares_memory(first.history, first.ratio)
    args['previous'] = first.history
    second = variable_ratio_drive.run(**args)
    args['previous'] = second.history.copy()
    args['previous'][1] = first.history[1]
    args['target'].fill(-8)
    third = variable_ratio_drive.run(**args)
    np.testing.assert_array_equal(first.history, 1.5)
    np.testing.assert_array_equal(second.history, 2)
    np.testing.assert_array_equal(third.history[:, 0], [1.75, 1.25, 1.75])
    args['dt'] = 0
    frozen = variable_ratio_drive.run(**args)
    np.testing.assert_array_equal(frozen.history, args['previous'])
    np.testing.assert_array_equal(frozen.ratio_rate, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_virtual_work(dtype, nenv):
    rng = np.random.default_rng(153 + nenv)
    args = _case(dtype, nenv, 4, 3)
    for name in ('actuator_length', 'actuator_moment', 'qvel', 'previous', 'target'):
        field = args[name]
        field[:] = rng.integers(-16, 17, field.shape) / 8
    args['command'][:] = rng.choice([-8.4, -0.37, 1.31, 8.4], args['command'].shape)
    args['rise'] = [0, 1.5, 4, 3]
    args['fall'] = [3, 2, 0, 5]
    args['lower'], args['upper'] = -2, 2
    args['target'] *= 3
    args['drive_efficiency'] = np.array([0.83, 1, 0.77, 0.9], dtype)
    args['regen_efficiency'] = np.array([0.71, 0.65, 1, 0.87], dtype)
    args['speed'][:, 1] = [1, 2, 3, 4]
    before = {name: np.copy(value) for name, value in args.items()}
    result = variable_ratio_drive.run(**args)
    for name, value in args.items():
        np.testing.assert_array_equal(value, before[name])

    length, moment, velocity, old, goal, command = (args[name].astype(float) for name in
        ('actuator_length', 'actuator_moment', 'qvel', 'previous', 'target', 'command'))
    dt = args['dt']
    ratio = old.copy()
    for env, axis in np.ndindex(old.shape):
        start = old[env, axis]
        distance = min(2, max(-2, goal[env, axis])) - start
        limit = args['rise' if distance > 0 else 'fall'][axis] * dt
        ratio[env, axis] += np.sign(distance) * min(abs(distance), limit)
    rate = (ratio - old) / dt

    def differential(displacement, change):
        forward = (ratio + change) * (length + displacement)
        backward = (ratio - change) * (length - displacement)
        return (forward - backward) / 2

    travel = np.einsum('eij,ej->ei', moment, velocity)
    shaft = differential(travel, rate)
    limit = np.empty_like(shaft)
    for env, axis in np.ndindex(shaft.shape):
        curve = 'brake' if command[env, axis] * shaft[env, axis] < 0 else 'drive'
        limit[env, axis] = np.interp(abs(shaft[env, axis]), args['speed'][axis], args[curve][axis])
    torque = np.sign(command) * np.minimum(abs(command), limit)
    source = torque * shaft
    delivered = np.where(source > 0, source * args['drive_efficiency'], source / args['regen_efficiency'])
    effort = np.divide(delivered, shaft, where=shaft != 0, out=torque.copy())
    load_power = effort * differential(travel, 0)
    adjustment = effort * differential(0, rate)
    contributions = np.stack([effort * differential(column, 0) for column in moment.transpose(2, 0, 1)], axis=2)
    errors = []

    def check(actual, expected, scale=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
        error = np.max(abs(actual.astype(float) - expected) / bound)
        assert error <= 1
        errors.append(error)

    np.testing.assert_array_equal(result.ratio, ratio)
    np.testing.assert_array_equal(result.history, ratio)
    assert result.saturated.dtype == np.bool_
    near = abs(abs(command) - limit) < 16 * np.finfo(dtype).eps * (1 + limit)
    assert near.mean() <= 0.01
    np.testing.assert_array_equal(result.saturated, abs(command) > limit)
    check(result.ratio_rate, rate)
    check(result.input_length, ratio * length)
    check(result.adjustment_velocity, differential(0, rate))
    check(result.input_velocity, shaft)
    check(result.motor_torque, torque)
    check(result.actuator_force, effort * differential(1, 0))
    check(result.adjustment_force, effort * differential(0, 1))
    check(result.qfrc_actuator, contributions.sum(axis=1), abs(contributions).sum(axis=1))
    check(result.shaft_power, source)
    check(result.load_power, load_power)
    check(result.adjustment_power, adjustment)
    check(result.adjustment_work, effort * differential(0, ratio - old))
    check(result.loss_power, source - delivered, abs(source) + abs(delivered))
    assert np.all(result.loss_power >= 0)
    check(result.load_power + result.adjustment_power + result.loss_power, source,
          abs(load_power) + abs(adjustment) + abs(source - delivered))


@pytest.mark.parametrize(('field', 'value'), [('dt', -1), ('rise', -1), ('lower', 2), ('upper', -4),
                                             ('drive_efficiency', 0), ('regen_efficiency', 1.1)])
def test_invalid_parameters(dtype, field, value):
    args = _case(dtype)
    args[field] = value
    with pytest.raises(ValueError):
        variable_ratio_drive.run(**args)
