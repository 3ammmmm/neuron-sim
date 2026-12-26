"""Enumerate command boundaries and solve independent end-state equations.

Compare every submitted field on both NKI execution paths.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_motion_envelope import reference as pd_motion_envelope
from neuron_sim.actuation.pd.pd_motion_envelope import reference as numpy_ref


def _case(dtype, count=1, **changes):
    inputs = dict(
        qpos=0, qvel=0, desired_qpos=2, desired_qvel=3, previous_qpos=0, previous_qvel=0,
        kp=5, kd=2, timestep=0.25, lower=-2, upper=2, velocity_min=-5, velocity_max=5,
        acceleration_min=-24, acceleration_max=24, position_rate=8, velocity_rate=32,
        position_weight=4, velocity_weight=1, qfrc_applied=0.5, force_min=-20, force_max=20,
    )
    inputs.update(changes)
    mass = np.asarray(inputs.pop('inertia', [[2]]), dtype=dtype)
    shape = (count, mass.shape[-1])
    fields = {name: np.broadcast_to(np.asarray(value, dtype=dtype), (count,) if name == 'timestep' else shape).copy()
              for name, value in inputs.items()}
    fields['inertia'] = np.broadcast_to(mass, (*shape, shape[1])).copy()
    return fields


def _enumerate(qpos, qvel, desired_qpos, desired_qvel, previous_qpos, previous_qvel, timestep,
               lower, upper, velocity_min, velocity_max, acceleration_min, acceleration_max,
               position_rate, velocity_rate, position_weight, velocity_weight, **unused):
    dt = timestep
    system = [[position_weight, 0, 1], [0, velocity_weight, -dt], [1, -dt, 0]]
    rhs = [position_weight * desired_qpos, velocity_weight * desired_qvel, qpos]
    candidates = [np.linalg.solve(system, rhs)[:2]]
    for position in (lower, upper, previous_qpos - position_rate * dt, previous_qpos + position_rate * dt):
        candidates.append((position, (position - qpos) / dt))
    for speed in (velocity_min, velocity_max, previous_qvel - velocity_rate * dt, previous_qvel + velocity_rate * dt,
                  qvel + dt * acceleration_min, qvel + dt * acceleration_max):
        candidates.append((qpos + dt * speed, speed))
    valid = []
    for position, speed in candidates:
        if (lower <= position <= upper and velocity_min <= speed <= velocity_max
                and acceleration_min <= (speed - qvel) / dt <= acceleration_max
                and abs(position - previous_qpos) <= position_rate * dt
                and abs(speed - previous_qvel) <= velocity_rate * dt):
            cost = position_weight * (position - desired_qpos)**2 + velocity_weight * (speed - desired_qvel)**2
            valid.append((cost, position, speed))
    return (True, *min(valid)[1:]) if valid else (False, previous_qpos, previous_qvel)


def _reference(inputs):
    rows = []
    for env, mass in enumerate(inputs['inertia'].astype(np.float64)):
        fields = {key: value[env].astype(np.float64) for key, value in inputs.items() if key != 'inertia'}
        dt = fields.pop('timestep')
        commands = [_enumerate(timestep=dt, **{key: value[axis] for key, value in fields.items()})
                    for axis in range(len(mass))]
        feasible, position, speed = np.asarray(commands).T
        identity = np.eye(len(mass))
        stiffness, damping = np.diag(fields['kp']), np.diag(fields['kd'])
        load = fields['qfrc_applied']
        system = np.block([[mass, -dt * identity], [damping + dt * stiffness, identity]])
        rhs = np.r_[mass @ fields['qvel'] + dt * load, stiffness @ (position - fields['qpos']) + damping @ speed]
        raw = np.linalg.solve(system, rhs)[len(mass):]
        force = np.clip(raw, fields['force_min'], fields['force_max'])
        acceleration = np.linalg.solve(mass, load + force)
        velocity = fields['qvel'] + dt * acceleration
        rows.append((feasible, position, speed, raw, force, acceleration, fields['qpos'] + dt * velocity, velocity))
    return np.stack(rows, axis=1)


def _reference_check(inputs):
    original = {name: value.copy() for name, value in inputs.items()}
    expected = _reference(inputs)
    result = pd_motion_envelope.step(**inputs)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, original[name])
    dtype = inputs['inertia'].dtype
    assert result.feasible.dtype == np.bool_
    np.testing.assert_array_equal(result.feasible, expected[0].astype(bool))
    actual = (result.target_qpos, result.target_qvel, result.unlimited_force, result.actuator_force,
              result.qacc, result.qpos, result.qvel)
    assert all(value.dtype == dtype for value in actual)
    error = np.abs(np.stack(actual).astype(np.float64) - expected[1:])
    ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(expected[1:])))
    assert ratio.max() <= 1
    for history, target, previous in zip(result.history, actual[:2], ('previous_qpos', 'previous_qvel'), strict=True):
        np.testing.assert_array_equal(history, target, strict=True)
        assert not np.shares_memory(history, target) and not np.shares_memory(history, inputs[previous])
        np.testing.assert_array_equal(target[~result.feasible], inputs[previous][~result.feasible])
    for bound in ('force_min', 'force_max'):
        saturated = expected[4] == inputs[bound]
        np.testing.assert_array_equal(result.actuator_force[saturated], inputs[bound][saturated])
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize(('bounds', 'speed'), [
    (dict(lower=-0.375, upper=0.375), 1.5),
    (dict(velocity_min=-2, velocity_max=2), 2),
    (dict(acceleration_min=-3, acceleration_max=3), 0.75),
    (dict(position_rate=1.25), 1.25),
    (dict(velocity_rate=7), 1.75),
])
def test_each_boundary(dtype, bounds, speed, direction):
    result = _reference_check(_case(dtype, desired_qpos=direction * 2, desired_qvel=direction * 3, **bounds))
    assert result.target_qvel.item() == direction * speed
    assert result.target_qpos.item() == direction * speed / 4


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('wp', 'wv'), [(0, 2), (2, 0), (16, 1), (1, 3)])
def test_weighted_pair_not_independent_clips(dtype, wp, wv):
    inputs = _case(dtype, desired_qpos=0.75, desired_qvel=-1, position_weight=wp, velocity_weight=wv)
    result = _reference_check(inputs)
    assert result.target_qpos.item() == result.target_qvel.item() / 4
    assert (result.target_qpos.item(), result.target_qvel.item()) != (0.75, -1)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty_holds_pair_then_recovers(dtype):
    inputs = _case(dtype, qpos=1, qvel=2, upper=1, acceleration_min=-1, previous_qpos=0.75, previous_qvel=-1)
    held = _reference_check(inputs)
    assert not held.feasible.item()
    assert held.qpos.item() > 1
    inputs.update(previous_qpos=held.history[0], previous_qvel=held.history[1], qpos=held.qpos, qvel=held.qvel)
    inputs['acceleration_min'].fill(-32)
    recovered = _reference_check(inputs)
    assert recovered.feasible.item() and recovered.target_qvel.item() < 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_singleton(dtype):
    result = _reference_check(_case(dtype, qpos=-0.25, previous_qpos=0, position_rate=0, velocity_min=1))
    assert result.feasible.item()
    assert result.target_qpos.item() == 0 and result.target_qvel.item() == 1


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_variable_step_reversal(dtype):
    inputs = _case(dtype, position_rate=1, velocity_rate=4, force_min=-1, force_max=1)
    for dt, command, position in [(0.25, 8, 0.25), (0.125, -9, 0.125), (0.5, -9, -0.375)]:
        inputs['timestep'].fill(dt)
        inputs['desired_qpos'].fill(command)
        inputs['desired_qvel'].fill(command)
        result = _reference_check(inputs)
        assert result.feasible.item() and result.target_qpos.item() == position
        assert np.sign(result.target_qvel.item()) == np.sign(position)
        inputs.update(qpos=result.qpos, qvel=result.qvel,
                      previous_qpos=result.history[0], previous_qvel=result.history[1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_velocity_history_survives_saturation(dtype):
    inputs = _case(dtype, velocity_rate=2, force_min=-0.25, force_max=0.25)
    first = _reference_check(inputs)
    assert first.target_qvel.item() == 0.5 and first.qvel.item() != 0.5
    inputs.update(qpos=first.qpos, qvel=first.qvel,
                  previous_qpos=first.history[0], previous_qvel=first.history[1])
    inputs['desired_qvel'].fill(-4)
    inputs['desired_qpos'].fill(-2)
    inputs['timestep'].fill(0.375)
    second = _reference_check(inputs)
    assert second.target_qvel.item() == -0.25 and second.actuator_force.item() == -0.25


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_coupled_response(dtype, count):
    index = np.arange(count)
    inputs = _case(dtype, count, inertia=[[3, 1], [1, 2]], timestep=(1 + index % 2) / 8,
                   qpos=[0.25, -0.125], qvel=[-0.5, 0.25], previous_qpos=[0.25, -0.25],
                   previous_qvel=[0, -0.5], velocity_rate=[8, 4], desired_qpos=[2, -3],
                   desired_qvel=np.column_stack((index % 5, -index % 7 - 4)), force_max=[0.5, 20],
                   qfrc_applied=[0.25, -0.5], position_weight=[3, 2], velocity_weight=[2, 1])
    inputs['previous_qpos'][1::3, 1] = 3
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.feasible[:, 1], index % 3 != 1)
    assert result.unlimited_force[0, 0] > result.actuator_force[0, 0]
    assert result.qacc[0, 1] != (result.actuator_force[0, 1] - 0.5) / 2


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('invalid', [dict(timestep=0), dict(lower=3), dict(velocity_rate=-1),
                                     dict(position_weight=0, velocity_weight=0), dict(desired_qvel=np.nan)])
def test_invalid_inputs(dtype, invalid):
    with pytest.raises(ValueError):
        pd_motion_envelope.step(**_case(dtype, **invalid))


def _compiled(program, data, folder):
    from neuron_sim.actuation.pd.pd_motion_envelope import kernel
    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(program.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, tiles = compiled.compile_trn2(program.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0 and len(tiles) == len(program.writes)
        compiled.instruction_counts(str(artifacts))
        for index, tile in enumerate(tiles):
            assert tile.shape == (128, program.G, data.qpos.shape[1], 1)
            assert tile.dtype == (np.int32 if index == 0 else np.float32)
        assert np.isin(tiles[0], [0, 1]).all()
        chunks.append([tile.reshape(-1, data.qpos.shape[1]) for tile in tiles])
    outputs = [np.concatenate(parts)[:data.nenv] for parts in zip(*chunks, strict=True)]
    outputs[0] = outputs[0].astype(bool)
    return kernel.StepResult(*outputs[:3], tuple(outputs[3:5]), *outputs[5:])


def _kernel_check(actual, expected, inputs):
    np.testing.assert_array_equal(actual.feasible, expected.feasible, strict=True)
    for result, target, previous in zip(actual.history, actual[1:3], ('previous_qpos', 'previous_qvel'), strict=True):
        np.testing.assert_array_equal(result.view(np.uint32), target.view(np.uint32), strict=True)
        assert not np.shares_memory(result, target)
        held = ~expected.feasible
        np.testing.assert_array_equal(target[held].view(np.uint32), inputs[previous][held].view(np.uint32))
    for bound in ('force_min', 'force_max'):
        clipped = expected.actuator_force == inputs[bound]
        np.testing.assert_array_equal(actual.actuator_force[clipped].view(np.uint32),
                                      inputs[bound][clipped].view(np.uint32))
    for name in expected._fields[1:]:
        got = np.asarray(getattr(actual, name))
        ref = np.asarray(getattr(expected, name))
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        assert np.isfinite(got).all()
        error = np.abs(got.astype(np.float64) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(ref.astype(np.float64))))
        assert ratio.max() <= 1, name


@pytest.fixture
def run(level, tmp_path):
    from neuron_sim.actuation.pd.pd_motion_envelope import kernel
    from tests.support import kernel_contract_checks as _testing

    programs = {}
    frame = 0

    def advance(inputs, group=1):
        nonlocal frame
        expected = numpy_ref.step(**inputs)
        if level == 'nki':
            with _testing.simulator_only():
                actual = kernel.step(**inputs, G=group)
        else:
            size = inputs['qpos'].shape[1]
            if (size, group) not in programs:
                programs[size, group] = kernel.build(nv=size, G=group)
            program = programs[size, group]
            actual = _compiled(program, kernel.bind(**inputs), tmp_path / str(frame))
        frame += 1
        _kernel_check(actual, expected, inputs)
        return actual

    return advance


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('bounds,speeds', [
    (dict(lower=-0.375, upper=0.25), [-1.5, 1]),
    (dict(velocity_min=-2, velocity_max=0.5), [-2, 0.5]),
    (dict(acceleration_min=-3, acceleration_max=5), [-0.75, 1.25]),
    (dict(position_rate=1.25), [-1.25, 1.25]),
    (dict(velocity_rate=7), [-1.75, 1.75]),
])
def test_active_bounds(run, bounds, speeds):
    inputs = _case(np.float32, 2, desired_qpos=[[-2], [2]], desired_qvel=[[-3], [3]], **bounds)
    result = run(inputs)
    np.testing.assert_array_equal(result.target_qvel[:, 0], speeds)
    np.testing.assert_array_equal(result.target_qpos[:, 0], np.asarray(speeds) / 4)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_weighted_projection(run):
    inputs = _case(np.float32, 3, desired_qpos=0.75, desired_qvel=-1,
                   position_weight=[[0], [2], [16]], velocity_weight=[[2], [0], [1]])
    result = run(inputs)
    np.testing.assert_array_equal(result.target_qvel[:, 0], [-1, 3, 1])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_singleton_tail(run):
    inputs = _case(np.float32, 129, qpos=-0.25, velocity_min=1)
    inputs['position_rate'][-1] = 0
    result = run(inputs)
    assert result.feasible[-1, 0] and result.target_qvel[-1, 0] == 1 and result.target_qpos[-1, 0] == 0


def _commit(inputs, result):
    inputs.update(qpos=result.qpos, qvel=result.qvel, previous_qpos=result.history[0], previous_qvel=result.history[1])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_hold_recover(run):
    inputs = _case(np.float32, qpos=1, qvel=2, upper=1, acceleration_min=-1, previous_qpos=0.75, previous_qvel=-1)
    held = run(inputs)
    assert not held.feasible.item() and held.qpos.item() > 1
    _commit(inputs, held)
    inputs['acceleration_min'].fill(-32)
    recovered = run(inputs)
    assert recovered.feasible.item() and recovered.target_qvel.item() < 0


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_replan(run):
    inputs = _case(np.float32, position_rate=1, velocity_rate=4, force_min=-1, force_max=1)
    for dt, command, position in [(0.25, 8, 0.25), (0.125, -9, 0.125), (0.5, -9, -0.375)]:
        inputs['timestep'].fill(dt)
        inputs['desired_qpos'].fill(command)
        inputs['desired_qvel'].fill(command)
        result = run(inputs)
        assert result.target_qpos.item() == position
        _commit(inputs, result)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_velocity_history(run):
    inputs = _case(np.float32, velocity_rate=2, force_min=-0.25, force_max=0.25)
    first = run(inputs)
    assert first.target_qvel.item() == 0.5 and first.qvel.item() != 0.5
    _commit(inputs, first)
    inputs['timestep'].fill(0.375)
    inputs['desired_qpos'].fill(-2)
    inputs['desired_qvel'].fill(-4)
    second = run(inputs)
    assert second.target_qvel.item() == -0.25 and second.actuator_force.item() == -0.25


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,group', [(7, 1), (129, 1), (129, 2)])
def test_coupled(run, count, group):
    index = np.arange(count)
    inputs = _case(np.float32, count, inertia=[[3, 1], [1, 2]], timestep=(1 + index % 3) / 10,
                   qpos=[0.25, -0.125], qvel=[-0.5, 0.25], previous_qpos=[0.25, -0.25],
                   previous_qvel=[0, -0.5], velocity_rate=[8, 4], desired_qpos=[2, -3],
                   desired_qvel=np.column_stack((index % 5, -index % 7 - 4)), force_max=[0.5, 20],
                   qfrc_applied=[0.25, -0.5], position_weight=[3, 2], velocity_weight=[2, 1])
    inputs['inertia'][:, 0, 0] += index / 128
    inputs['previous_qpos'][1::3, 1] = 3
    result = run(inputs, group)
    np.testing.assert_array_equal(result.feasible[:, 1], index % 3 != 1)
    assert result.unlimited_force[0, 0] > result.actuator_force[0, 0]
    assert result.qacc[0, 1] != (result.actuator_force[0, 1] - 0.5) / 2
