"""Closed-form tank histories and independent end-state momentum equations.

Both execution levels use the same float32 frames and check every committed field.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_energy_tank import reference
from neuron_sim.actuation.pd.pd_energy_tank.reference import step


def _single(dtype, velocity, target, energy, capacity=8, ratio=1, **kwargs):
    return step(np.ones((1, 1, 1), dtype=dtype), [[[1]]], 0, [[velocity]], 0, target, 0, 1,
                1, [[0]], energy, capacity, ratio, **kwargs)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('energy', [0, 1, 4, 6])
def test_actual_debit(dtype, energy):
    result = _single(dtype, 0, 4, energy)
    force = min(2, energy / 2)
    np.testing.assert_array_equal(result.demand, 4)
    np.testing.assert_array_equal(result.actuator_force, force)
    np.testing.assert_array_equal(result.qvel, force)
    np.testing.assert_array_equal(result.actual_work, force**2)
    np.testing.assert_array_equal(result.spent, force**2)
    np.testing.assert_array_equal(result.energy, energy - force**2)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('energy', 'ratio', 'stored', 'overflow'), [
    (0, 0, 0, 0), (0, .25, .25, 0), (.875, .5, .125, .375), (1, 1, 0, 1),
])
def test_regeneration(dtype, energy, ratio, stored, overflow):
    result = _single(dtype, 2, 0, energy, 1, ratio)
    np.testing.assert_array_equal(result.actual_work, -1)
    np.testing.assert_array_equal(result.braking, 1)
    np.testing.assert_array_equal(result.recovered, stored)
    np.testing.assert_array_equal(result.overflow, overflow)
    np.testing.assert_array_equal(result.dissipated, 1 - stored)
    np.testing.assert_array_equal(result.energy, energy + stored)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_exhaust_recharge_and_reuse(dtype):
    velocity, energy = 0, 6
    worst = 0
    for target, speed, balance in [(2, 1, 5), (3, 2, 3), (4, 3, 0), (5, 3, 0),
                                   (1, 2, 1), (4, 2 + 1 / 3, 2 / 9)]:
        result = _single(dtype, velocity, target, energy, ratio=.5)
        worst = max(worst, _check(dtype, 'qvel', result.qvel, np.array([[speed]])),
                    _check(dtype, 'energy', result.energy, np.array([[balance]])))
        velocity, energy = result.qvel.item(), result.energy


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('capacity', 'spent', 'braking', 'stored'), [(0, 0, 1, 0), (3, 2, 2, 1)])
def test_opposed_drives_no_netting(dtype, capacity, spent, braking, stored):
    result = step(np.ones((1, 1, 1), dtype=dtype), [[[1], [1], [1]]], 0, [[2]], 0, [5, 2, 3],
                  0, 1, 1, [[0, 1, 2]], capacity, capacity, .5)
    np.testing.assert_array_equal(result.demand, 6)
    np.testing.assert_array_equal(result.scale, capacity / 6)
    np.testing.assert_array_equal(result.spent, spent)
    np.testing.assert_array_equal(result.braking, braking)
    np.testing.assert_array_equal(result.recovered, stored)
    np.testing.assert_array_equal(result.energy, capacity - spent + stored)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('balance', 'forces', 'work', 'end'), [
    (0, [0, 0, 0], [0, 0, 0], 0), (.5, [.5, -1, 0], [-.25, .5, 0], .125),
])
def test_reversed_work_and_overdraft(dtype, balance, forces, work, end):
    result = step(np.ones((1, 1, 1), dtype=dtype), [[[1], [1], [1]]], 0, [[0]], 0, [3, 0, 1],
                  0, 1, 1, [[0, 1, 2]], balance, 1, .5)
    np.testing.assert_array_equal(result.predicted_work, [[2, -1, 0]])
    np.testing.assert_array_equal(result.actuator_force, [forces])
    np.testing.assert_array_equal(result.actual_work, [work])
    np.testing.assert_array_equal(result.energy, end)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reset_before_hold_and_allocation(dtype):
    identity = np.broadcast_to(np.eye(2, dtype=dtype), (3, 2, 2))
    energy = np.array([[1, 2], [3, 4], [5, 6]], dtype=dtype)
    result = step(identity, identity, 0, np.zeros((3, 2)), 0, 4, 0, 1, 1, [[0], [1]], energy, 8, 1,
                  reset=[True, False, True], initial_energy=[0, 1], enabled=[[True], [False], [False]])
    np.testing.assert_array_equal(result.energy, [[0, .75], [3, 4], [0, 1]])
    np.testing.assert_array_equal(result.qvel, [[0, .5], [0, 0], [0, 0]])
    np.testing.assert_array_equal(energy, [[1, 2], [3, 4], [5, 6]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('balance', 'capacity', 'ratio'), [(-1, 1, 0), (2, 1, 1), (0, 1, -.1), (0, 1, 1.1)])
def test_invalid_tank(dtype, balance, capacity, ratio):
    with pytest.raises(ValueError):
        _single(dtype, 0, 2, balance, capacity, ratio)


def _check(dtype, field, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == dtype, field
    error = np.abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), (field, ratio.max())
    return ratio.max()


def _dense(mass, moment, length, velocity, balance, inputs, row):
    target, speed, kp, kd, applied, capacity, efficiency, initial = (
        inputs[key][row].astype(float) for key in ('target_length', 'target_velocity', 'kp', 'kd',
                                                   'qfrc_applied', 'capacity', 'recovery_ratio', 'initial_energy')
    )
    dt = float(inputs['timestep'][row])
    tanks = [[index for index in slots if index >= 0] for slots in inputs['group_slots']]
    active = inputs['enabled'][row] & np.isin(np.arange(len(moment)), inputs['group_slots'])
    balance = np.where(inputs['reset'][row], initial, balance)
    gains = np.diag(active * (kd + dt * kp))
    system = np.block([[mass, -dt * moment.T], [gains @ moment, np.eye(len(moment))]])
    momentum = mass @ velocity + dt * applied
    rhs = np.r_[momentum, active * (kp * (target - length) + kd * speed)]
    solution = np.linalg.solve(system, rhs)
    raw = solution[len(mass):]
    predicted = raw * (moment @ (dt * solution[:len(mass)]))
    force = raw.copy()
    demand = np.zeros_like(balance)
    scale = np.ones_like(balance)
    for group, members in enumerate(tanks):
        positive = [index for index in members if predicted[index] > 0]
        demand[group] = sum(predicted[index] for index in positive)
        if demand[group] > balance[group]:
            scale[group] = balance[group] / demand[group]
            force[positive] *= scale[group]
    while True:
        load = moment.T @ force
        end = np.linalg.solve(mass, momentum + dt * load)
        work = force * (moment @ (dt * end))
        spent = np.array([sum(max(work[index], 0) for index in members) for members in tanks])
        if np.all(spent <= balance):
            break
        for group in np.flatnonzero(spent > balance):
            for index in tanks[group]:
                if work[index] > 0:
                    force[index] = 0
    braking = np.array([sum(max(-work[index], 0) for index in members) for members in tanks])
    uncapped = balance - spent + efficiency * braking
    overflow = np.maximum(uncapped - capacity, 0)
    credit = efficiency * braking - overflow
    return (raw, predicted, demand, scale, force, load, end, work, spent, braking, credit, overflow,
            braking - credit, np.minimum(uncapped, capacity))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_history(dtype, nenv):
    rng = np.random.default_rng(180)

    def batch(values):
        return np.broadcast_to(np.array(values, dtype=dtype), (nenv, *np.shape(values))).copy()

    mass = batch([[2, .375], [.375, 1.5]])
    moment = batch([[1, .25], [-.5, 1], [.375, -.75], [1, 1]])
    velocity = rng.uniform(-.4, .4, (nenv, 2)).astype(dtype)
    length = batch([.25, -.125, 0, .5])
    energy = batch([.02, .01, .25])
    inputs = dict(target_length=batch([1, -.75, .5, 1]), target_velocity=batch([.25, .5, -.25, .5]),
                  kp=batch([2, 1, 1.5, 2]), kd=batch([1, .75, .25, 1]), qfrc_applied=batch([.25, -.5]),
                  timestep=rng.uniform(.04, .08, nenv).astype(dtype), group_slots=[[2, 0], [1, -1], [-1, -1]],
                  capacity=batch([.05, .025, .5]), recovery_ratio=batch([.5, .75, 1]),
                  initial_energy=batch([.01, 0, .125]), enabled=np.ones((nenv, 4), bool),
                  reset=np.zeros((nenv, 3), bool))
    inputs['enabled'][1::4, 0] = False
    inputs['enabled'][3::7] = False
    reference = [value.astype(float) for value in (mass, moment, length, velocity, energy)]
    worst = 0
    for frame in range(6):
        inputs['reset'][::3, 1] = frame == 2
        inputs['reset'][1::4, 0] = frame == 4
        if frame == 3:
            inputs['target_length'] *= -1
        rows = [_dense(*row, inputs, index) for index, row in enumerate(zip(*reference, strict=True))]
        expected = list(map(np.stack, zip(*rows, strict=True)))
        result = step(mass, moment, length, velocity, energy=energy, **inputs)
        for field, actual, wanted in zip(result._fields, result, expected, strict=True):
            worst = max(worst, _check(dtype, field, actual, wanted))
        np.testing.assert_array_equal(result.actuator_force[~inputs['enabled']], 0)
        np.testing.assert_array_equal(result.actuator_force[:, 3], 0)
        np.testing.assert_array_equal(result.energy[:, 2], energy[:, 2])
        assert np.all(result.spent <= np.where(inputs['reset'], inputs['initial_energy'], energy))
        assert np.all((result.energy >= 0) & (result.energy <= inputs['capacity']))
        velocity, energy = result.qvel, result.energy
        length += inputs['timestep'][:, None] * (moment @ velocity[..., None])[..., 0]
        reference[3], reference[4] = expected[6], expected[-1]
        reference[2] += inputs['timestep'][:, None] * (reference[1] @ reference[3][..., None])[..., 0]


@pytest.fixture(params=[pytest.param("nki", marks=pytest.mark.simulator),
                        pytest.param("trn2", marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.actuation.pd.pd_energy_tank import kernel as tank
    from tests.support import kernel_contract_checks as _testing

    launches = 0

    def execute(program, **inputs):
        nonlocal launches
        expected = reference.step(**inputs)
        assert program.writes == expected._fields
        if request.param == "nki":
            with _testing.simulator_only():
                state = program.simulate(tank.bind(**inputs))
            result = tank.TankResult(*(getattr(state, name) for name in program.writes))
        else:
            from tests.support import compiled

            data = tank.bind(**inputs)
            batches = []
            for args in program.batches(data):
                folder = tmp_path / str(launches)
                folder.mkdir()
                neff, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert len(outputs) == len(program.writes)
                if not launches:
                    (folder / "sg00/instruction_stats.txt").read_text()
                launches += 1
                batches.append(outputs)
            result = tank.TankResult(*(np.concatenate(parts).reshape(-1, parts[0].shape[2])[:data.nenv]
                                       for parts in zip(*batches, strict=True)))
        worst = 0.
        for name, actual, wanted in zip(program.writes, result, expected, strict=True):
            assert actual.dtype == wanted.dtype == np.float32 and actual.shape == wanted.shape
            bound = 16 * np.finfo(np.float32).eps * (1 + abs(wanted.astype(float)))
            ratios = abs(actual.astype(float) - wanted) / bound
            assert np.all(ratios <= 1), (name, ratios.max(), np.unravel_index(ratios.argmax(), ratios.shape))
            worst = max(worst, ratios.max())
        return result

    return execute


@pytest.mark.simulator
@pytest.mark.parametrize("balance,target", [(0, [3, 0, 1]), (.5, [3, 0, 1]), (3, [5, 2, 3]), (0, [5, 2, 3])])
def test_coupled_cut_and_braking(run, balance, target):
    from neuron_sim.actuation.pd.pd_energy_tank import kernel as tank

    slots = [[0, 1, 2]]
    program = tank.build(nv=1, nu=3, group_slots=slots)
    result = run(program, inertia=np.ones((1, 1, 1), np.float32), actuator_moment=[[[1], [1], [1]]],
                 actuator_length=0, qvel=[[0 if target[0] == 3 else 2]], target_length=0, target_velocity=target,
                 kp=0, kd=1, timestep=1, group_slots=slots, energy=balance, capacity=3, recovery_ratio=.5)
    if target[0] == 3:
        np.testing.assert_array_equal(result.actuator_force, [[.5, -1, 0]] if balance else [[0, 0, 0]])
    else:
        np.testing.assert_array_equal(result.demand, 6)
        np.testing.assert_array_equal(result.braking, 2 if balance else 1)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [7, 129])
def test_dense(run, nenv):
    from neuron_sim.actuation.pd.pd_energy_tank import kernel as tank

    rng = np.random.default_rng(118 + nenv)
    slots = [[2, 0], [1, -1], [-1, -1]]
    program = tank.build(nv=2, nu=4, group_slots=slots)
    mass = np.broadcast_to(np.array([[2, .375], [.375, 1.5]], np.float32), (nenv, 2, 2))
    enabled = rng.random((nenv, 4)) > .2
    reset = np.arange(nenv) % 5 == 1
    result = run(program, inertia=mass, actuator_moment=rng.uniform(-1, 1, (nenv, 4, 2)).astype(np.float32),
                 actuator_length=[.25, -.125, 0, .5], qvel=rng.uniform(-.4, .4, (nenv, 2)).astype(np.float32),
                 target_length=[1, -.75, .5, 1], target_velocity=[.25, .5, -.25, .5], kp=[2, 1, 1.5, 2],
                 kd=[1, .75, .25, 1], timestep=rng.uniform(.04, .08, nenv).astype(np.float32), group_slots=slots,
                 energy=[.02, .01, .25], capacity=[.05, .025, .5], recovery_ratio=[.5, .75, 1], reset=reset,
                 initial_energy=[.01, 0, .125], enabled=enabled, qfrc_applied=[.25, -.5])
    np.testing.assert_array_equal(result.actuator_force[~enabled], 0)
    np.testing.assert_array_equal(result.actuator_force[:, 3], 0)
    np.testing.assert_array_equal(result.energy[:, 2], np.where(reset, .125, .25))


@pytest.mark.simulator
def test_history(run):
    from neuron_sim.actuation.pd.pd_energy_tank import kernel as tank

    slots = [[0], [1]]
    program = tank.build(nv=2, nu=2, group_slots=slots)
    identity = np.broadcast_to(np.eye(2, dtype=np.float32), (129, 2, 2))
    velocity = np.zeros((129, 2), np.float32)
    length = np.zeros_like(velocity)
    energy = np.full_like(velocity, 9)
    reset = np.zeros_like(velocity, bool)
    for frame, (target, capacity, ratio) in enumerate([(4, 9, 0), (1, 1, .5), (.5, 2, 1), (0, 2, 0), (3, 2, .5)]):
        reset[[3, 128], 0] = frame == 3
        result = run(program, inertia=identity, actuator_moment=identity, actuator_length=length, qvel=velocity,
                     target_length=0, target_velocity=target, kp=0, kd=3, timestep=1, group_slots=slots, energy=energy,
                     capacity=capacity, recovery_ratio=ratio, reset=reset, initial_energy=[.25, 0], enabled=frame != 3)
        velocity, energy = result.qvel, result.energy
        length += velocity
        if frame == 0:
            np.testing.assert_array_equal(energy, 0)
            np.testing.assert_array_equal(result.spent, 9)
        elif frame == 1:
            np.testing.assert_array_equal(result.recovered, 1)
            np.testing.assert_array_equal(result.overflow, .125)
        elif frame == 2:
            np.testing.assert_array_equal(energy, 1.5625)
        elif frame == 3:
            np.testing.assert_array_equal(energy, np.where(reset, .25, 1.5625))
        else:
            assert 0 < energy[-1, 0] < .25
            assert energy[-1, 1] == energy[0, 1] != energy[-1, 0]
