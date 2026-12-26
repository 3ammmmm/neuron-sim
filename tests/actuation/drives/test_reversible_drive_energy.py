"""Compare both device paths, including gross work across reversals.

Scalar port-work checks for the reversible rotor step.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.reversible_drive_energy import reference as numpy_ref
from neuron_sim.actuation.drives.reversible_drive_energy import reference as reversible_drive_energy
from tests.support import compiled
from tests.support.chip_probe import resources


def _case(name):
    if name == 'tail':
        rng = np.random.default_rng(104)
        shape = (129, 6)
        return (rng.uniform(-3, 3, shape).astype('f'), rng.uniform(-4, 4, shape).astype('f'),
                rng.uniform(-3, 3, shape).astype('f'), .35, rng.uniform(.5, 2, (129, 1)), [-3, 1, -2, 2, -1, 4],
                rng.uniform(.5, 1, 6), rng.uniform(.4, 1, shape), rng.uniform(0, 1, shape))
    speed, motor, external, *params = {
        'mixed': ([4, 4, -4, -4], [4, -2, -4, 2], [-3, 8, 3, -8], 1, 1, 2, .75, .5, np.inf),
        'free': ([1, 2, -3, 0], [-2, 0, -2, 2], [0] * 4, .5, 1, 2, .8, .5, np.inf),
        'negative': ([2, -3, 1], [1, -2, -1], [3, 4, -5], .3, [1, 2, .7], [-2, -1, -3], .7, .4, .1),
        'cap': ([4] * 4, [-2] * 4, [8] * 4, 1, 1, 2, .8, .5, [0, .25, 8, np.inf]),
        'reverse': ([1, -1, 1, -1], [-3, 3, -3, 3], [-2, 2, -2, 2], 1, 1, 2, .5, .5, [0, .1, 1, np.inf]),
        'stall': ([0, 0, 0, 0, 0, 1], [0, 1, 2, 4, 5, 2], [-4] * 6, 1, 1, 2, .5, .5, np.inf),
        'ideal': ([2, -1, 3, 0], [-4, 1, 3, 0], [-2, 3, 0, 4], .5, 1, -2, 1, 1, np.inf),
        'single': ([1], [-3], [-2], .2, 1, 2, .5, .5, np.inf),
        'coast': ([2, -1, 0], [0] * 3, [0] * 3, .1, 2, -3, .6, .9, 0),
        'balanced': ([1, -1], [-2, 2], [0, 0], 1, 1, 1, 1, 1, .125),
        'passive': ([2, -3, 0], [0] * 3, [-3, 1, 5], .8, .75, 2, .5, .25, np.inf),
    }[name]
    state = [np.array(value, np.float32, ndmin=2) for value in (speed, motor, external)]
    if name == 'negative':
        state = [value * np.linspace(-1, 1, 7, dtype='f')[:, None] for value in state]
    return (*state, *params)


def _compiled(args, sizes, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.reversible_drive_energy import kernel as drive

    shape = args[0].shape
    kernel = drive.build(nu=shape[1], group_sizes=sizes)
    fields = [np.broadcast_to(np.asarray(value, 'f'), shape) for value in args]
    data = SimpleNamespace(nenv=shape[0], **dict(zip(kernel.reads, fields, strict=True)))
    compiler = compiled.namespace()
    chunks = []
    for index, batch in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](kernel.function, *batch, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
        stats = resources(folder)
        assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        for value, width in zip(outputs, [shape[1]] * 7 + [len(sizes)] * 2, strict=True):
            assert value.shape == (128, 1, 1, width)
        chunks.append(outputs)
    return drive.ReversibleDriveResult(*(np.concatenate(parts)[:shape[0], 0, 0] for parts in zip(*chunks, strict=True)))


def _check(args, sizes, result):
    reference = numpy_ref.run(*args)
    unlimited = numpy_ref.run(*args[:-1])
    supply = reference.motor_work + unlimited.recoverable_energy
    starts = np.cumsum((0, *sizes[:-1]))
    totals = [np.add.reduceat(value, starts, axis=1) for value in (supply, reference.recoverable_energy)]
    ratios = {}
    for name, actual, expected in zip(result._fields, result, (*reference, *totals), strict=True):
        assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
        target = expected.astype(float)
        ratio = np.abs(actual - target) / (16 * np.finfo('f').eps * (np.abs(target) + 1))
        ratios[name] = ratio.max().item()
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))
    assert (result.transmission_loss >= 0).all()
    assert (result.recoverable_energy >= 0).all()
    assert (result.recoverable_energy <= np.asarray(args[-1], 'f')).all()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name', ['mixed', 'free', 'negative', 'cap', 'reverse', 'stall', 'ideal', 'single',
                                  'coast', 'balanced', 'passive', 'tail'])
def test_drive(level, name, tmp_path):
    from neuron_sim.actuation.drives.reversible_drive_energy import kernel as drive

    args = _case(name)
    sizes = {'tail': (1, 3, 2), 'reverse': (2, 2), 'mixed': (1, 3)}.get(name, (args[0].shape[1],))
    result = drive.run(*args, group_sizes=sizes) if level == 'nki' else _compiled(args, sizes, tmp_path)
    _check(args, sizes, result)
    if name == 'free':
        np.testing.assert_array_equal(result.rotor_velocity, [[0, 2, -4, 1]])
        for value in (result.load_torque, result.load_work, result.transmission_loss):
            np.testing.assert_array_equal(value, 0)
    elif name == 'cap':
        np.testing.assert_array_equal(result.recoverable_energy, [[0, .25, 8, 8]])
        np.testing.assert_array_equal(result.group_supply, 0)
    elif name == 'stall':
        np.testing.assert_array_equal(result.rotor_velocity, [[-1, 0, 0, 0, 1, 0]])
        for value in result[2:7]:
            np.testing.assert_array_equal(value[:, 1:4], 0)
    elif name == 'ideal':
        np.testing.assert_array_equal(result.transmission_loss, 0)
    elif name == 'single':
        np.testing.assert_array_equal(result.rotor_velocity, 0)
    elif name == 'balanced':
        np.testing.assert_array_equal(result.motor_work, 0)
        np.testing.assert_array_equal(result.group_supply, 1)
        np.testing.assert_array_equal(result.group_recovery, .25)
    elif name == 'coast':
        np.testing.assert_array_equal(result.rotor_velocity, args[0])
        for value in result[2:]:
            np.testing.assert_array_equal(value, 0)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _axis(speed, motor, external, dt, inertia, gear, drive, back, limit):
    def reaction(direction):
        incoming = external * (direction / gear) > 0
        return external * (back if incoming else 1 / drive) / gear

    start = speed
    left = dt
    motor_work = load_work = loss = recovered = 0.0
    for _ in range(2):
        if speed:
            torque = reaction(speed)
        elif motor + reaction(1) > 0:
            torque = reaction(1)
        elif motor + reaction(-1) < 0:
            torque = reaction(-1)
        else:
            break
        net = motor + torque
        duration = left
        if speed * net < 0:
            duration = min(left, -inertia * speed / net)
        distance = speed * duration + net * duration**2 / (2 * inertia)
        output = -external * (distance / gear)
        load_work += output
        motor_work += motor * distance
        recovered += max(0, -motor * distance)
        loss += output * (1 / drive - 1) if output > 0 else -output * (1 - back)
        left -= duration
        speed = 0.0 if left else speed + net * duration / inertia
        if not left:
            break
    average = inertia * (speed - start) / dt - motor
    change = inertia * (speed**2 - start**2) / 2
    return average, speed, motor_work, load_work, change, loss, min(limit, recovered)


def _reference_check(dtype, speed, motor, external, dt=0.5, inertia=1, gear=2, drive=0.8, back=0.5, limit=np.inf):
    state = [np.array(value, dtype, ndmin=2) for value in (speed, motor, external)]
    args = [*state, dt, inertia, gear, drive, back, limit]
    before = [np.copy(value) for value in args]
    with np.errstate(all='raise'):
        result = reversible_drive_energy.run(*args)
    for value, original in zip(args, before, strict=True):
        np.testing.assert_array_equal(value, original)
    shape = state[0].shape
    values = [np.broadcast_to(np.asarray(value, dtype), shape).astype(float) for value in args]
    expected = np.empty((7, *shape))
    for index in np.ndindex(shape):
        expected[:, *index] = _axis(*(float(value[index]) for value in values))
    start, command, _, step, mass, *_ = values
    reaction, end, work, delivered, change, loss, _ = expected
    scales = np.abs(expected)
    scales[0] = np.abs(command) + np.abs(reaction + command)
    scales[1] = np.abs(start) + np.abs(end - start)
    scales[4] = mass * (start**2 + end**2) / 2
    ratios = []

    def check(actual, reference, scale):
        assert actual.shape == shape and actual.dtype == dtype
        ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
        ratios.append(ratio.max())
        assert ratio.max() <= 1

    for actual, reference, scale in zip(result, expected, scales, strict=True):
        check(actual, reference, scale)
    check(result.load_work + result.kinetic_change + result.transmission_loss, work,
          np.abs(delivered) + np.abs(change) + loss)
    check(start.astype(dtype) + (state[1] + result.load_torque) * step.astype(dtype) / mass.astype(dtype), end,
          np.abs(start) + (np.abs(command) + np.abs(reaction)) * step / mass)
    assert np.all(result.transmission_loss >= 0)
    assert np.all((result.recoverable_energy >= 0) & (result.recoverable_energy <= values[-1]))
    return result


@pytest.mark.parametrize('gear', [-2, 2])
@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('drive, back', [(1, 1), (0.75, 0.5)])
def test_power_flow(dtype, gear, direction, drive, back):
    result = _reference_check(dtype, np.full(3, direction * 4), np.array([4, -2, 0]) * direction,
                              np.array([-1.5, 2, 2]) * gear * direction, gear=gear, drive=drive, back=back)
    assert result.load_work[0, 0] > 0
    assert result.load_work[0, 1] < 0
    assert result.recoverable_energy[0, 1] == -result.motor_work[0, 1]
    assert result.recoverable_energy[0, 2] == 0
    if drive == 1:
        np.testing.assert_array_equal(result.transmission_loss, 0)


@pytest.mark.parametrize('limit, recovered', [(0, 0), (0.25, 0.25), (1, 0.5), (np.inf, 0.5)])
def test_free_rotor(dtype, limit, recovered):
    result = _reference_check(dtype, [1, 2, -3, 0], [-2, 0, -2, 2], [0] * 4, limit=limit)
    np.testing.assert_array_equal(result.rotor_velocity, [[0, 2, -4, 1]])
    np.testing.assert_array_equal(result.recoverable_energy, [[recovered, 0, 0, 0]])
    for field in (result.load_torque, result.transmission_loss, result.load_work):
        np.testing.assert_array_equal(field, 0)


def test_backdrive(dtype):
    result = _reference_check(dtype, 4, -2, 8, dt=1)
    assert result.load_work.item() == -16
    assert result.kinetic_change.item() == 0
    assert result.transmission_loss.item() == 8
    assert result.recoverable_energy.item() == 8


@pytest.mark.parametrize('direction', [-1, 1])
def test_reversal(dtype, direction):
    result = _reference_check(dtype, direction, -3 * direction, -2 * direction, dt=1, drive=0.5)
    assert result.rotor_velocity.item() == dtype(-3.5 * direction) * dtype(0.8)
    assert result.motor_work.item() > 0
    assert result.recoverable_energy.item() == dtype(3) * dtype(0.1)
    split = _reference_check(dtype, direction, -3 * direction, -2 * direction, dt=0.2, drive=0.5)
    assert split.rotor_velocity.item() == 0


def test_stall_and_restart(dtype):
    result = _reference_check(dtype, [0, 0, 0, 0, 0, 1], [0, 1, 2, 4, 5, 2], [-4] * 6, dt=1, drive=0.5)
    np.testing.assert_array_equal(result.rotor_velocity, [[-1, 0, 0, 0, 1, 0]])
    for field in result[2:]:
        np.testing.assert_array_equal(field[:, 1:4], 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch(dtype, nenv):
    rng = np.random.default_rng(104)
    shape = (nenv, 6)
    _reference_check(dtype, rng.uniform(-3, 3, shape), rng.uniform(-4, 4, shape), rng.uniform(-3, 3, shape),
                     dt=0.35, inertia=rng.uniform(0.5, 2, (nenv, 1)), gear=[-3, 1, -2, 2, -1, 4],
                     drive=rng.uniform(0.5, 1, 6), back=rng.uniform(0.4, 1, shape), limit=rng.uniform(0, 1, shape))


@pytest.mark.parametrize('name, value', [
    ('inertia', 0), ('inertia', np.inf), ('gear', 0), ('gear', np.nan), ('timestep', -1), ('timestep', [1]),
    ('drive_efficiency', 0), ('drive_efficiency', 1.1), ('backdrive_efficiency', np.nan),
    ('backdrive_efficiency', -1), ('recovery_limit', -1), ('recovery_limit', np.nan),
])
def test_invalid_parameter(name, value):
    params = dict(timestep=1, inertia=1, gear=1, drive_efficiency=1, backdrive_efficiency=1)
    params[name] = value
    idle = np.zeros((1, 2))
    with pytest.raises(ValueError):
        reversible_drive_energy.run(idle, idle, idle, **params)


@pytest.mark.parametrize('other', [np.zeros(2), np.zeros((2, 1)), np.zeros((1, 2), np.float32)])
def test_invalid_state(other):
    idle = np.zeros((1, 2))
    with pytest.raises(ValueError):
        reversible_drive_energy.run(idle, idle, other, 1, 1, 1, 1, 1)
