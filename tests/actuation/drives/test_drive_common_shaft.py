"""Analytic shaft cases and unreduced rotor/shaft constraint solves, and runtime shaft membership, reflected
loads and end-of-step rotor work.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_common_shaft import reference as drive
from neuron_sim.actuation.drives.drive_common_shaft import reference as numpy_ref


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def _pair(dtype):
    return dict(shaft_velocity=np.array([[1]], dtype), load_inertia=2, load_torque=-2,
                shaft_id=[0, 0], gear=[2, -3], rotor_inertia=[1, 2], rotor_damping=[2, 1],
                rotor_torque=np.array([[4, -2]], dtype), timestep=0.5, load_damping=1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_signed_gears(dtype):
    result = drive.run(**_pair(dtype))
    np.testing.assert_array_equal(result.effective_inertia, [[24]])
    np.testing.assert_array_equal(result.effective_damping, [[18]])
    np.testing.assert_array_equal(result.drive_torque, [[14]])
    _reference_check(result.shaft_acceleration, [[-2 / 11]])
    _reference_check(result.shaft_velocity, [[10 / 11]])
    _reference_check(result.rotor_velocity, [[20 / 11, -30 / 11]])
    _reference_check(result.reaction_torque, [[-8 / 11, 4 / 11]])
    _reference_check(result.drive_power, [[80 / 11, 60 / 11]])
    _reference_check(result.transmitted_power, [[160 / 121, 120 / 121]])
    assert not result.support_torque.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed(dtype):
    result = drive.run(**_pair(dtype), fixed=True)
    np.testing.assert_array_equal(result.support_torque, [[-12]])
    np.testing.assert_array_equal(result.reaction_torque, [[-4, 2]])
    for field in (result.shaft_velocity, result.shaft_acceleration, result.rotor_velocity,
                  result.drive_power, result.transmitted_power):
        assert not field.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('ids,enabled', [([-1, -1], True), ([0, 99], False)])
def test_disconnected(dtype, ids, enabled):
    state = _pair(dtype)
    state.update(shaft_id=ids, enabled=enabled, gear=np.nan, rotor_damping=np.nan)
    state['rotor_torque'][:] = np.nan
    result = drive.run(**state)
    _reference_check(result.shaft_velocity, [[0.4]])
    assert not result.drive_torque.any()
    for field in result[6:]:
        assert not field.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_rotors(dtype):
    result = drive.run(np.array([[0, -2]], dtype), [1, 2], [3, 0], np.empty(0, int), 1, 1,
                       np.empty((1, 0), dtype), 0.25)
    np.testing.assert_array_equal(result.shaft_velocity, [[0.75, -2]])
    for field in result[6:]:
        assert field.shape == (1, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_opposed_at_rest(dtype):
    state = _pair(dtype)
    state.update(load_torque=0, gear=[2, 4])
    state['shaft_velocity'][:] = 0
    result = drive.run(**state)
    assert not result.shaft_velocity.any() and not result.drive_power.any()
    np.testing.assert_array_equal(result.reaction_torque, [[-4, 2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_step(dtype):
    state = _pair(dtype)
    state.update(timestep=0)
    result = drive.run(**state)
    np.testing.assert_array_equal(result.shaft_velocity, state['shaft_velocity'])
    np.testing.assert_array_equal(result.shaft_acceleration, [[-0.25]])
    np.testing.assert_array_equal(result.rotor_velocity, [[2, -3]])


def _batch(dtype, nenv):
    rng = np.random.default_rng(431)
    shafts, rotors = (nenv, 4), (nenv, 9)

    def sample(shape, low, high):
        return rng.uniform(low, high, shape).astype(dtype)

    return dict(shaft_velocity=sample(shafts, -1, 1), load_inertia=sample(shafts, 1, 3),
                load_torque=sample(shafts, -2, 2), load_damping=sample(shafts, 0, 1),
                fixed=rng.random(shafts) < 0.2, shaft_id=rng.integers(-1, 4, rotors),
                gear=rng.choice([-2, -0.5, 0.75, 1.5, 2.5], rotors).astype(dtype),
                rotor_inertia=sample(rotors, 0.25, 1), rotor_damping=sample(rotors, 0, 1),
                rotor_torque=sample(rotors, -2, 2), enabled=rng.random(rotors) > 0.15, timestep=0.125)


def _constrained(state, result):
    data = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
            for key, value in state.items()}
    speed = data['shaft_velocity']
    dt = data['timestep']
    expected = [np.zeros_like(field, dtype=float) for field in result]
    mass, drag, drive_sum, accel, velocity, support, omega, reaction, power, transmitted = expected
    drive_scale = np.zeros_like(speed)
    reaction_scale = np.zeros_like(omega)
    for env, shaft in np.ndindex(speed.shape):
        index = (env, shaft)
        members = (env, data['enabled'][env] & (data['shaft_id'][env] == shaft))
        gear = data['gear'][members]
        locked = data['fixed'][index]
        initial = 0 if locked else speed[index]
        inertia = np.r_[data['load_inertia'][index], data['rotor_inertia'][members]]
        damping = np.r_[data['load_damping'][index], data['rotor_damping'][members]]
        effort = np.r_[data['load_torque'][index], data['rotor_torque'][members]]
        unit_speed = np.r_[1, gear]
        mass[index] = inertia @ np.square(unit_speed)
        drag[index] = damping @ np.square(unit_speed)
        drive_sum[index] = gear @ effort[1:]
        drive_scale[index] = abs(gear) @ abs(effort[1:])
        count = len(inertia)
        constraints = np.eye(count)[1:].copy()
        constraints[:, 0] = -gear
        if locked:
            constraints = np.vstack((constraints, np.eye(count)[0]))
        rows = len(constraints)
        system = np.block([[np.diag(inertia + dt * damping), -constraints.T],
                           [constraints, np.zeros((rows, rows))]])
        rhs = np.r_[effort - damping * unit_speed * initial, np.zeros(rows)]
        solution = np.linalg.solve(system, rhs)
        final = initial * unit_speed + dt * solution[:count]
        accel[index] = solution[0]
        velocity[index] = final[0]
        if locked:
            support[index] = solution[-1]
        omega[members] = final[1:]
        reaction[members] = solution[count:count + len(gear)]
        reaction_scale[members] = (abs(inertia[1:] * solution[1:count]) + abs(damping[1:] * final[1:])
                                   + abs(effort[1:]))
        power[members] = effort[1:] * final[1:]
        transmitted[members] = -reaction[members] * gear * final[0]
    scales = {'drive_torque': drive_scale, 'reaction_torque': reaction_scale,
              'support_torque': drive_scale + abs(data['load_torque'])}
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == state['shaft_velocity'].dtype
        _reference_check(actual, reference, scales.get(name))
    disconnected = ~data['enabled'] | (data['shaft_id'] == -1)
    for field in result[6:]:
        assert not field[disconnected].any()
    assert not result.shaft_velocity[data['fixed']].any()
    assert not result.shaft_acceleration[data['fixed']].any()
    assert not result.support_torque[~data['fixed']].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_three_steps(dtype, nenv):
    state = _batch(dtype, nenv)
    for _ in range(3):
        before = {key: np.copy(value) for key, value in state.items()}
        result = drive.run(**state)
        for key, value in state.items():
            np.testing.assert_array_equal(value, before[key])
        _constrained(state, result)
        state.update(shaft_velocity=result.shaft_velocity, shaft_id=np.roll(state['shaft_id'], 2, axis=1),
                     enabled=np.roll(state['enabled'], 1, axis=1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_relabel_shafts(dtype):
    state = _batch(dtype, 129)
    original = drive.run(**state)
    order = np.array([2, 0, 3, 1])
    for key in ('shaft_velocity', 'load_inertia', 'load_torque', 'load_damping', 'fixed'):
        state[key] = state[key][:, order]
    state['shaft_id'] = np.r_[np.argsort(order), -1][state['shaft_id']]
    permuted = drive.run(**state)
    for position, (actual, previous) in enumerate(zip(permuted, original, strict=True)):
        np.testing.assert_array_equal(actual, previous[:, order] if position < 6 else previous)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('change', [dict(shaft_id=[0, 1]), dict(shaft_id=[0.0, 0.0]), dict(rotor_damping=-1),
                                    dict(load_inertia=0, rotor_inertia=0), dict(timestep=-1), dict(gear=np.inf)])
def test_invalid(dtype, change):
    with pytest.raises(ValueError):
        drive.run(**(_pair(dtype) | change))


def _frames(case, nenv):
    if case in ('multi', 'advance'):
        env = np.arange(nenv)[:, None]
        state = dict(shaft_velocity=np.tile(np.array([1, -0.5, 0.25], np.float32), (nenv, 1)),
                     load_inertia=[2, 3, 4], load_torque=[1, -0.5, 0.25], load_damping=[0.5, 0, 1],
                     rotor_inertia=[1, 0.5, 0.125, 2, 1], rotor_damping=[0.25, 1, 0, 0.125, 0.5],
                     timestep=0.125)
        for step in range(3 if case == 'advance' else 1):
            ids = (env + [0, 1, 0, 2, 1] + step) % 3
            ids[::4, 2] = -1
            if case == 'multi':
                ids[1::3] = [1, 1, 1, 0, 0]
            state.update(shaft_id=ids, fixed=(env + np.arange(3) + step) % 7 == 0,
                         enabled=(env + np.arange(5) + step) % 5 != 0,
                         gear=np.array([-2, 1.5, 0.5, 3, -1]) * (-1)**step,
                         rotor_torque=([1, -2, 0.25, 1.5, -1] + (env + step) / 128).astype(np.float32))
            yield state
        return

    state = dict(shaft_velocity=np.array([[1]], np.float32), load_inertia=2, load_torque=-2,
                 shaft_id=[0, 0], gear=[2, -3], rotor_inertia=[1, 2], rotor_damping=[2, 1],
                 rotor_torque=np.array([[4, -2]], np.float32), timestep=0.5, load_damping=1)
    if case == 'opposed':
        state.update(gear=[2, 4], load_torque=0, shaft_velocity=np.zeros((1, 1), np.float32))
    elif case == 'locked':
        state.update(fixed=True, load_inertia=0, rotor_inertia=0, rotor_damping=0, load_damping=0)
    elif case == 'offline':
        state.update(shaft_id=[-1, 99], enabled=[True, False], gear=np.nan, rotor_damping=np.inf,
                     rotor_torque=np.full((1, 2), np.nan, np.float32))
    elif case == 'empty':
        state.update(shaft_id=np.empty(0, int), gear=1, rotor_inertia=1, rotor_damping=0,
                     rotor_torque=np.empty((1, 0), np.float32))
    elif case == 'instant':
        state.update(timestep=0)
    elif case == 'neutral':
        state.update(gear=[0, -1])
    elif case == 'rotors_only':
        state.update(load_inertia=0, load_torque=0, load_damping=0)
    yield state


def _compiled(kernel, data, folder, count):
    from neuron_sim.actuation.drives.drive_common_shaft import kernel as drive
    from tests.support.compiled import compile_trn2

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for field, output in zip(drive.BINDING.writes, outputs, strict=True):
            assert output.shape == (128, 1, getattr(data, field).shape[1], 1)
        chunks.append(tuple(output[:, 0, :, 0] for output in outputs))
    return drive.ShaftResult(*(np.concatenate(parts)[:data.nenv, :count if index >= 6 else None]
                               for index, parts in enumerate(zip(*chunks, strict=True))))


def _check(case, state, actual, expected):
    peak = 0.
    for name, value, ref in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype == np.float32
        error = abs(value.astype(float) - ref)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float)))
        ratio = np.max(error / bound, initial=0.)
        assert ratio <= 1, (case, name, ratio)
        peak = max(peak, ratio)
    fixed = np.broadcast_to(state.get('fixed', False), expected.shaft_velocity.shape)
    inactive = (np.asarray(state['shaft_id']) == -1) | ~np.asarray(state.get('enabled', True))
    inactive = np.broadcast_to(inactive, expected.rotor_velocity.shape)
    for index, (value, ref) in enumerate(zip(actual, expected, strict=True)):
        if index in (3, 4):
            mask = fixed
        elif index == 5:
            mask = ~fixed
        elif index >= 6:
            mask = inactive
        else:
            continue
        np.testing.assert_array_equal(value[mask].view(np.uint32), ref[mask].view(np.uint32))
    if case == 'signed':
        np.testing.assert_array_equal(actual.effective_inertia, [[24]])
        np.testing.assert_array_equal(actual.drive_torque, [[14]])
    if case in ('locked', 'opposed', 'instant'):
        np.testing.assert_array_equal(actual.shaft_velocity, expected.shaft_velocity)
        if case != 'instant':
            for index in (3, 6, 8, 9):
                np.testing.assert_array_equal(actual[index], expected[index])
    return peak


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('signed', 1), ('opposed', 1), ('locked', 1), ('offline', 1),
                                       ('empty', 1), ('instant', 1), ('neutral', 1), ('rotors_only', 1),
                                       ('multi', 7), ('multi', 129), ('advance', 7), ('advance', 129)])
def test_shaft(level, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.actuation.drives.drive_common_shaft import kernel as drive

    kernel = None
    for step, state in enumerate(_frames(case, nenv)):
        expected = numpy_ref.run(**state)
        if level == 'nki':
            actual = drive.run(**state)
        else:
            count = state['rotor_torque'].shape[1]
            if kernel is None:
                kernel = drive.build(state['shaft_velocity'].shape[1], max(count, 1))
            actual = _compiled(kernel, drive.prepare(**state), tmp_path / str(step), count)
        _check(case, state, actual, expected)
        state['shaft_velocity'] = actual.shaft_velocity
