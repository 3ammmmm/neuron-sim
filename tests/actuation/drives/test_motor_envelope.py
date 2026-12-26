"""Motor envelopes: float32 checks shared by the two independent NKI execution levels, the lowered trn2
instruction stream including real tail batches, and scalar interpolation and virtual-work checks of the
reference.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.motor_envelope import reference as numpy_ref
from neuron_sim.actuation.drives.motor_envelope import reference as motor_envelope

CASES = ('rest', 'reverse', 'brake', 'drive', 'knots', 'no_load', 'overspeed', 'released', 'disabled',
         'shared', 'flip', 'curves', 'one', 'seven', 'tail', 'equal')


def inputs(case, nenv=None):
    if nenv is None:
        nenv = {'one': 1, 'seven': 7, 'tail': 129, 'equal': 129}.get(case, 5)
    speed = np.array([[0, 2, 5, 8], [0, 1, 4, 6], [0, 3, 5, 9]], np.float32)
    drive = np.array([[8, 6, 4, 0], [6, 5, 2, 0], [7, 8, 3, 0]], np.float32)
    brake = np.array([[2, 3, 4, 5], [7, 3, 2, 1], [4, 6, 3, 2]], np.float32)
    moment = np.tile(np.array([[1, 0], [-2, 1], [0.5, -1]], np.float32), (nenv, 1, 1))
    qvel = np.tile(np.array([1, -1], np.float32), (nenv, 1))
    command = np.tile(np.array([12, -10, -9], np.float32), (nenv, 1))
    valid = np.ones(command.shape, bool)
    if case == 'rest':
        qvel.fill(0)
    elif case == 'reverse':
        qvel *= -1
    elif case == 'brake':
        command[:] = [-12, 10, -9]
    elif case == 'drive':
        command[:, 2] = 9
    elif case == 'knots':
        qvel[:, 0] = [-5, -2, 0, 2, 5]
    elif case == 'no_load':
        qvel[:] = [8, 10]
    elif case == 'overspeed':
        qvel *= 20
    elif case == 'released':
        command[:] = [0.5, -0.75, 0]
    elif case == 'disabled':
        valid[::2] = False
        valid[1::2, 1] = False
    elif case == 'flip':
        moment *= -1
    elif case == 'curves':
        speed[:, 1:] *= 1.25
        drive *= 0.75
        brake *= 1.5
    elif case in ('one', 'seven', 'tail', 'equal'):
        rng = np.random.default_rng(131 + nenv)
        moment[:] = rng.uniform(-1, 1, moment.shape)
        qvel[:] = rng.uniform(-4, 4, qvel.shape)
        command[:] = rng.uniform(-11, 11, command.shape)
        valid[:] = rng.random(command.shape) > 0.2
        valid[-1] = True
        if case == 'equal':
            moment[-1, 0] = [-1, 0]
            qvel[-1] = [2, -1]
            command[-1, 0] = -6
    else:
        assert case == 'shared'
    moment[~valid] = np.nan
    command[~valid] = np.nan
    return moment, qvel, command, speed, drive, brake, valid


def check(args, actual):
    moment, qvel, command, speed, drive, brake, valid = args
    reference = numpy_ref.run(*args)
    valid = np.broadcast_to(valid, command.shape)
    masked = np.where(valid[..., None], moment, 0).astype(float)
    scales = (np.abs(masked * qvel[:, None, :]).sum(axis=2), np.abs(reference.actuator_force.astype(float)),
              np.abs(masked * reference.actuator_force[..., None]).sum(axis=1),
              np.abs(reference.shaft_power.astype(float)))
    tolerance = 16 * float(np.finfo(np.float32).eps)
    probe = np.copysign(np.full_like(command, np.finfo(np.float32).max / 64), command)
    limits = np.abs(numpy_ref.run(moment, qvel, probe, speed, drive, brake, valid).actuator_force.astype(float))
    near = valid & (np.abs(np.abs(command.astype(float)) - limits) < tolerance * (limits + 1))
    assert near.sum() <= 0.01 * valid.sum()
    assert actual.saturated.dtype == np.bool_
    np.testing.assert_array_equal(actual.saturated, reference.saturated)
    at_end = (np.abs(reference.actuator_velocity) >= speed[:, -1]) | (reference.actuator_velocity == 0)
    np.testing.assert_array_equal(actual.actuator_force[at_end], reference.actuator_force[at_end])
    free = ~reference.saturated
    np.testing.assert_array_equal(actual.actuator_force[free], reference.actuator_force[free])
    worst = (0., 0, '')
    for name, scale in zip(reference._fields[:-1], scales, strict=True):
        result, expected = getattr(actual, name), getattr(reference, name)
        assert result.shape == expected.shape and result.dtype == np.float32
        ratio = np.abs(result.astype(float) - expected) / (tolerance * (scale + 1))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, ratio[index], result[index], expected[index])
        worst = max(worst, (float(ratio[index]), int(index[0]), name))
        inactive = ~valid.any(axis=1) if name == 'qfrc_actuator' else ~valid
        np.testing.assert_array_equal(result[inactive], 0)


def execute(kernel, args, launch):
    from neuron_sim.actuation.drives.motor_envelope import kernel as motor_envelope

    data = motor_envelope.pack(*args)
    _, nu, nv = data.actuator_moment.shape
    tails = ((nu, 1), (nu, 1), (1, nv), (nu, 1), (nu, 1))
    outputs = []
    for batch in kernel.batches(data):
        result = launch(*batch)
        for array, tail in zip(result, tails, strict=True):
            assert array.shape == (128, kernel.G, *tail)
        assert result[-1].dtype == np.int32 and np.isin(result[-1], [0, 1]).all()
        outputs.append(result)
    assert len(outputs) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    fields = [np.concatenate(parts).reshape(-1, rows * cols)[:data.nenv]
              for parts, (rows, cols) in zip(zip(*outputs, strict=True), tails, strict=True)]
    actual = motor_envelope.MotorResult(*fields[:-1], fields[-1].astype(bool))
    check(args, actual)
    return actual


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.actuation.drives.motor_envelope import kernel as motor_envelope

    return motor_envelope.build(nu=3, nv=2, nk=4)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulated(kernel, case):
    execute(kernel, inputs(case), kernel.simulate_batch)


@pytest.mark.simulator
def test_grouped_stress():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.motor_envelope import kernel as motor_envelope

    grouped = motor_envelope.build(nu=3, nv=2, nk=4, G=4)
    assert 0 < grouped.sbuf_peak <= _conv.CAPACITY
    execute(grouped, inputs('tail', 2049), grouped.simulate_batch)


@pytest.mark.simulator
def test_two_knots_and_broadcast_mask():
    from neuron_sim.actuation.drives.motor_envelope import kernel as motor_envelope

    args = tuple(np.array(value, np.float32) for value in (
        [[[2]], [[-2]], [[0]]], [[1], [1], [1]], [[9], [9], [-9]], [[0, 4]], [[8, 0]], [[1, 3]]))
    result = motor_envelope.run(*args)
    check((*args, True), result)
    np.testing.assert_array_equal(result.qfrc_actuator[:, 0], [8, -4, 0])
    np.testing.assert_array_equal(result.actuator_force[:, 0], [4, 2, -8])


@pytest.mark.simulator
@pytest.mark.parametrize('table, row', [(3, [0, 2, 2, 3]), (4, [5, 4, 3, 1]), (5, [0, 1, np.nan, 3])])
def test_invalid_even_when_disabled(table, row):
    from neuron_sim.actuation.drives.motor_envelope import kernel as motor_envelope

    args = inputs('one')
    args[table][0] = row
    with pytest.raises(ValueError):
        motor_envelope.run(*args[:-1], valid=False)


@pytest.fixture(scope='module')
def compiled_kernel():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.motor_envelope import kernel as motor_envelope

    leaf = motor_envelope.build(nu=3, nv=2, nk=4)
    assert leaf.instructions['DMA'] == 12 and 0 < leaf.sbuf_peak <= _conv.CAPACITY
    return leaf


@pytest.fixture
def compiled_launch(tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    batches = count()

    def launch(kernel, *batch):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, result = compiled.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        (folder / 'sg00/instruction_stats.txt').read_text()
        return result

    return launch


@pytest.fixture
def run(compiled_kernel, compiled_launch):
    return lambda case: execute(compiled_kernel, inputs(case),
                                lambda *batch: compiled_launch(compiled_kernel, *batch))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(run, case):
    run(case)


@pytest.mark.compiled
def test_runtime_changes(run):
    initial = run('shared')
    np.testing.assert_array_equal(initial.qfrc_actuator[0], [10.5, 2])
    assert initial.saturated.all()
    changed = run('curves')
    assert np.all(initial.actuator_force != changed.actuator_force)
    flipped = run('flip')
    np.testing.assert_array_equal(flipped.actuator_velocity, -initial.actuator_velocity)
    assert not run('released').saturated.any()


@pytest.mark.compiled
def test_minimal_table(compiled_launch):
    from neuron_sim.actuation.drives.motor_envelope import kernel as motor_envelope

    kernel = motor_envelope.build()
    args = tuple(np.array(value, np.float32) for value in (
        [[[2]], [[-2]], [[0]]], [[1], [1], [1]], [[9], [9], [-9]], [[0, 4]], [[8, 0]], [[1, 3]]))
    execute(kernel, (*args, True), lambda *batch: compiled_launch(kernel, *batch))


def _check(moment, qvel, command, speed, drive, brake, valid=True):
    inputs = moment, qvel, command, speed, drive, brake, np.asarray(valid)
    original = [field.copy() for field in inputs]
    result = motor_envelope.run(*inputs)
    for field, before in zip(inputs, original, strict=True):
        np.testing.assert_array_equal(field, before)

    dtype = qvel.dtype
    enabled = np.broadcast_to(valid, command.shape)
    velocity = np.zeros(command.shape)
    force = np.zeros(command.shape)
    limit = np.zeros(command.shape)
    contributions = np.zeros(moment.shape)
    speed_terms = np.zeros(moment.shape)
    for env, motor in zip(*np.nonzero(enabled), strict=True):
        row = moment[env, motor].astype(float)
        speed_terms[env, motor] = row * qvel[env]
        omega = sum(speed_terms[env, motor])
        velocity[env, motor] = omega
        request = float(command[env, motor])
        curve = brake if omega * request < 0 else drive
        bound = np.interp(abs(omega), speed[motor], curve[motor])
        limit[env, motor] = bound
        torque = np.copysign(min(abs(request), bound), request)
        force[env, motor] = torque
        contributions[env, motor] = torque * row

    tolerance = 16 * np.finfo(dtype).eps
    gap = np.abs(command.astype(float)) - limit
    near = enabled & (np.abs(gap) < tolerance * (limit + 1))
    assert near.sum() <= 0.01 * enabled.sum()
    assert result.saturated.dtype == np.bool_
    np.testing.assert_array_equal(result.saturated, enabled & (gap > 0))
    ratios = []

    def compare(actual, expected, scale):
        assert actual.shape == expected.shape and actual.dtype == dtype
        ratio = np.abs(actual.astype(float) - expected) / (tolerance * (scale + 1))
        ratios.append(ratio.max(initial=0))
        assert ratios[-1] <= 1

    power = velocity * force
    compare(result.actuator_velocity, velocity, np.abs(speed_terms).sum(axis=2))
    compare(result.actuator_force, force, np.abs(force))
    compare(result.qfrc_actuator, contributions.sum(axis=1), np.abs(contributions).sum(axis=1))
    compare(result.shaft_power, power, np.abs(power))
    work = (result.qfrc_actuator * qvel).sum(axis=1)
    compare(work, power.sum(axis=1), np.abs(contributions * qvel[:, None, :]).sum(axis=(1, 2)))
    np.testing.assert_array_equal(result.shaft_power, result.actuator_force * result.actuator_velocity)
    for field in (result.actuator_velocity, result.actuator_force, result.shaft_power):
        np.testing.assert_array_equal(field[~enabled], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('omega, command, torque', [
    (0, -12, -8), (0, 10, 8), (1, 10, 7), (-1, -10, -7),
    (2, -10, -3), (-2, 10, 3), (4, -9, -4), (-4, -9, -3),
    (6, 1, 0), (-6, -1, 0), (8, -9, -5), (-8, 9, 5),
    (9, 7, 0), (-9, -7, 0), (3, 0, 0), (-3, 1, 1),
])
def test_quadrants(dtype, omega, command, torque):
    result = _check(np.ones((1, 1, 1), dtype), np.array([[omega]], dtype), np.array([[command]], dtype),
                    np.array([[0, 2, 6]], dtype), np.array([[8, 6, 0]], dtype), np.array([[2, 3, 5]], dtype))
    assert result.actuator_force.item() == torque
    assert result.shaft_power.item() == torque * omega


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_dofs(dtype, nenv):
    rng = np.random.default_rng(31)
    moment = rng.uniform(-1, 1, (nenv, 3, 2)).astype(dtype)
    qvel = rng.uniform(-5, 5, (nenv, 2)).astype(dtype)
    command = rng.uniform(-10, 10, (nenv, 3)).astype(dtype)
    valid = rng.random(command.shape) > 0.2
    valid[0] = True
    if nenv > 1:
        valid[1] = False
    if nenv == 129:
        valid[-1] = True
        moment[-1, 0] = [-1, 0]
        qvel[-1] = [2, -1]
        command[-1, 0] = -6
    moment[~valid] = np.nan
    command[~valid] = np.nan
    result = _check(moment, qvel, command, np.array([[0, 2, 6], [0, 1, 3], [0, 3, 7]], dtype),
                    np.array([[8, 6, 0], [4, 4, 0], [7, 2, 0]], dtype),
                    np.array([[2, 3, 5], [8, 3, 1], [4, 6, 3]], dtype), valid)
    if nenv > 1:
        np.testing.assert_array_equal(result.qfrc_actuator[1], 0)
    if nenv == 129:
        assert not result.saturated[-1, 0] and result.actuator_force[-1, 0] == -6


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_transmission_sign(dtype):
    result = _check(np.array([[[2]], [[-2]], [[0]]], dtype), np.ones((3, 1), dtype),
                    np.full((3, 1), 9, dtype), np.array([[0, 4]], dtype),
                    np.array([[8, 0]], dtype), np.array([[1, 3]], dtype))
    np.testing.assert_array_equal(result.qfrc_actuator[:, 0], [8, -4, 0])
    np.testing.assert_array_equal(result.shaft_power[:, 0], [8, -4, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('table, row', [
    ('speed', [1, 2, 4]), ('speed', [0, 2, 2]), ('speed', [0, 3, 2]), ('speed', [0, 1, np.inf]),
    ('drive', [4, -1, 0]), ('drive', [4, 2, 1]), ('brake', [1, np.nan, 3]), ('brake', [-1, 2, 3]),
    ('brake', [2, 1]),
])
def test_invalid_table_even_if_disabled(dtype, table, row):
    tables = dict(speed=[0, 2, 4], drive=[5, 2, 0], brake=[1, 2, 3])
    tables[table] = row
    with pytest.raises(ValueError, match='knots|limits|tables'):
        motor_envelope.run(np.ones((1, 1, 1), dtype), np.ones((1, 1), dtype), np.ones((1, 1), dtype),
                           **{name: np.array([values], dtype) for name, values in tables.items()}, valid=False)
