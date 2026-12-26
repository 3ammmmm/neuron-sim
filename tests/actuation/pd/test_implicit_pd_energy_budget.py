"""Independent end-state equations and analytic energy histories.

Run the same runtime budget transitions on NKI and on compiled trn2 programs.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.implicit_pd_energy_budget import reference as numpy_ref
from neuron_sim.actuation.pd.implicit_pd_energy_budget.reference import step


def _reference_check(dtype, result, expected):
    worst = 0.0
    for field, actual, reference in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape, field
        ratio = np.abs(actual.astype(float) - reference) / ((1 + np.abs(reference)) * 16 * np.finfo(dtype).eps)
        assert np.all(ratio <= 1), (field, ratio.max())
        worst = max(worst, ratio.max())


def _reference_dense(case, row):
    mass, moment, length, velocity, target, speed, kp, kd, applied, energy, capacity, limit = (
        case[name][row].astype(float) for name in (
            'inertia', 'actuator_moment', 'actuator_length', 'qvel', 'target_length', 'target_velocity',
            'kp', 'kd', 'qfrc_applied', 'energy', 'capacity', 'regen_limit',
        )
    )
    dt = float(case['timestep'][row])
    slots = case['group_slots']
    active = case['enabled'][row] & np.isin(np.arange(len(moment)), slots)
    stiffness = np.diag(kp * active)
    damping = np.diag(kd * active)
    identity = np.eye(len(moment))
    zero = np.zeros_like(identity)
    system = np.block([[mass, np.zeros_like(moment.T), -dt * moment.T],
                       [-dt * moment, identity, zero],
                       [damping @ moment, stiffness, identity]])
    rhs = np.concatenate([mass @ velocity + dt * applied, length, stiffness @ target + damping @ speed])
    solution = np.linalg.solve(system, rhs)
    predicted = solution[:len(mass)]
    raw = solution[-len(moment):]
    work = raw * (moment @ (dt * predicted))
    force = raw.copy()
    demand = np.zeros_like(energy)
    scale = np.ones_like(energy)
    for group, indices in enumerate(slots):
        positive = [index for index in indices if index >= 0 and work[index] > 0]
        demand[group] = sum(work[index] for index in positive)
        if demand[group] > energy[group]:
            scale[group] = energy[group] / demand[group]
            force[positive] *= scale[group]
    load = moment.T @ force
    actual = np.linalg.solve(mass, mass @ velocity + dt * (applied + load))
    signed = force * (moment @ (dt * actual))
    spent, recovered, lost = (np.zeros_like(energy) for _ in range(3))
    for group, indices in enumerate(slots):
        values = [signed[index] for index in indices if index >= 0]
        spent[group] = sum(value for value in values if value > 0)
        braking = -sum(value for value in values if value < 0)
        energy[group] = max(0, energy[group] - spent[group])
        recovered[group] = min(braking, limit[group], capacity[group] - energy[group])
        lost[group] = braking - recovered[group]
        energy[group] += recovered[group]
    return raw, predicted, work, demand, scale, force, load, actual, signed, spent, recovered, lost, energy


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_response(dtype, nenv):
    rng = np.random.default_rng(91)

    def batch(values):
        return np.asarray(values, dtype=dtype) * rng.uniform(.75, 1.25, (nenv, 1)).astype(dtype)

    case = dict(
        inertia=batch([1])[:, :, None] * np.array([[2, -.5], [-.5, 3]], dtype=dtype),
        actuator_moment=batch([1])[:, :, None] * np.array([[1, -.5], [-1, 0], [1, 1], [0, -1], [2, 1]], dtype=dtype),
        actuator_length=batch([0, .25, -.5, .5, 1]), qvel=batch([.5, -.25]),
        target_length=batch([1, -.5, -.25, -.5, 3]), target_velocity=batch([.5, -.25, 1, 0, 2]),
        kp=batch([2, 1, 2, 1, 5]), kd=batch([.25, .5, .25, .5, 1]), qfrc_applied=batch([-.5, .75]),
        timestep=batch([.125])[:, 0], group_slots=np.array([[1, 0], [3, 2], [-1, -1]]),
        energy=batch([.06, .02, .5]), capacity=batch([1, 1, 1]), regen_limit=batch([0, .025, .5]),
        enabled=np.ones((nenv, 5), dtype=bool),
    )
    case['energy'][1::3, 0] = 0
    case['enabled'][2::4, 1] = False
    case['enabled'][3::7] = False
    original = case['energy'].copy()
    rows = [_reference_dense(case, row) for row in range(nenv)]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    result = step(**case)
    _reference_check(dtype, result, expected)
    np.testing.assert_array_equal(case['energy'], original)
    np.testing.assert_array_equal(result.energy[:, 2], original[:, 2])
    np.testing.assert_array_equal(result.scale[:, 2], 1)
    np.testing.assert_array_equal(result.actuator_force[:, 4], 0)
    np.testing.assert_array_equal(result.actuator_force[~case['enabled']], 0)
    assert np.all((result.energy >= 0) & (result.energy <= case['capacity']))


def _single(dtype, velocity, target, energy, capacity=5, limit=0):
    return step(np.ones((1, 1, 1), dtype=dtype), [[[1]]], 0, [[velocity]], 0, target, 0, 1,
                1, [[0]], energy, capacity, limit)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('energy', [0, 1, 4, 5])
def test_settle_with_limited_velocity(dtype, energy):
    result = _single(dtype, 0, 4, energy)
    scale = min(1, energy / 4)
    force = 2 * scale
    work = force**2
    expected = [2, 2, 4, 4, scale, force, force, force, work, work, 0, 0, energy - work]
    _reference_check(dtype, result, [np.array([[value]], dtype=float) for value in expected])
    if energy == 0:
        np.testing.assert_array_equal(result.actual_work, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('energy', 'limit', 'credit'), [(0, 0, 0), (0, .25, .25), (.875, 2, .125), (0, 2, 1)])
def test_braking(dtype, energy, limit, credit):
    result = _single(dtype, 2, 0, energy, 1, limit)
    np.testing.assert_array_equal(result.actuator_force, -1)
    np.testing.assert_array_equal(result.actual_work, -1)
    np.testing.assert_array_equal(result.recovered, credit)
    np.testing.assert_array_equal(result.dissipated, 1 - credit)
    np.testing.assert_array_equal(result.energy, energy + credit)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_history(dtype):
    velocity, energy = 0, 1
    for target, speed, balance in [(2, 1, 0), (3, 1, 0), (0, .5, .25), (1.5, .75, .0625)]:
        result = _single(dtype, velocity, target, energy, 1, 1)
        np.testing.assert_array_equal(result.qvel, speed)
        np.testing.assert_array_equal(result.energy, balance)
        velocity, energy = result.qvel.item(), result.energy


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_opposed_shared_drives(dtype):
    result = step(np.ones((1, 1, 1), dtype=dtype), [[[1], [1]]], 0, [[2]], 0, [5, 2], 0, 1,
                  1, [[0, 1]], 3, 4, .5)
    expected = [[2, -1], [3], [6, -3], [6], [.5], [1, -1], [0], [2], [2, -2], [2], [.5], [1.5], [1.5]]
    _reference_check(dtype, result, [np.array([values], dtype=float) for values in expected])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reclassify_after_reversal(dtype):
    result = step(np.ones((1, 1, 1), dtype=dtype), [[[1], [1], [1]]], 0, [[0]], 0, [3, 0, 1], 0, 1,
                  1, [[0, 1, 2]], .5, 1, 1)
    np.testing.assert_array_equal(result.predicted_work, [[2, -1, 0]])
    np.testing.assert_array_equal(result.actual_work, [[-.25, .5, 0]])
    np.testing.assert_array_equal(result.spent, .5)
    np.testing.assert_array_equal(result.recovered, .25)
    np.testing.assert_array_equal(result.energy, .25)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_zero_work_at_rest_endpoint(dtype):
    result = _single(dtype, 1, -1, 0)
    np.testing.assert_array_equal(result.actuator_force, -1)
    np.testing.assert_array_equal(result.actual_work, 0)
    np.testing.assert_array_equal(result.scale, 1)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_group_isolation(dtype):
    result = step(np.eye(2, dtype=dtype)[None], np.eye(2)[None], 0, [[0, 0]], 0, 4, 0, 1,
                  1, [[1], [0]], [5, 0], 5)
    np.testing.assert_array_equal(result.scale, [[1, 0]])
    np.testing.assert_array_equal(result.qvel, [[0, 2]])
    np.testing.assert_array_equal(result.energy, [[1, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty_groups(dtype):
    result = step(np.ones((1, 1, 1), dtype=dtype), [[[1]]], 0, [[1]], 3, 4, 1, 1,
                  .5, np.empty((2, 0), dtype=int), [0, 1], 1, qfrc_applied=2)
    np.testing.assert_array_equal(result.qvel, 2)
    np.testing.assert_array_equal(result.actuator_force, 0)
    np.testing.assert_array_equal(result.energy, [[0, 1]])
    np.testing.assert_array_equal(result.scale, 1)


def _check(actual, reference):
    worst = (0., '', 0)
    for name, expected in reference._asdict().items():
        value = getattr(actual, name)
        assert value.shape == expected.shape and value.dtype == expected.dtype == np.float32
        assert np.isfinite(value).all(), name
        bound = (1 + abs(expected.astype(float))) * 16 * np.finfo(np.float32).eps
        ratio = abs(value.astype(float) - expected) / bound
        row = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        assert ratio.max() <= 1, (name, row, value[row], expected[row], ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(row)))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.actuation.pd.implicit_pd_energy_budget import kernel as device

    reference_step = numpy_ref.step
    builds = {}

    def evaluate(case, G=1):
        reference = reference_step(**case)
        data = device.bind(**case)
        _, nu, nv = data.actuator_moment.shape
        _, groups, width = data.group_slots.shape
        key = G, nv, nu, groups, width
        if key not in builds:
            builds[key] = device.build(G=G, nv=nv, nu=nu, ngroup=groups, nslot=width)
        kernel = builds[key]
        assert kernel.writes == reference._fields
        old_velocity, old_energy = data.qvel.copy(), data.energy.copy()
        with monkeypatch.context() as guard:
            guard.setattr(numpy_ref, 'step', lambda *args, **kwargs: pytest.fail('reference fallback'))
            if request.param == 'nki':
                actual = kernel.simulate(data)
            else:
                from tests.support import compiled

                chunks = []
                for batch in kernel.batches(data):
                    folder = tmp_path / str(len(list(tmp_path.iterdir())))
                    folder.mkdir()
                    neff, outputs = compiled.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
                    assert Path(neff).stat().st_size > 0
                    assert len(outputs) == len(kernel.writes)
                    for tile, expected in zip(outputs, reference, strict=True):
                        assert tile.shape == (128, G, expected.shape[1], 1) and tile.dtype == np.float32
                    chunks.append(outputs)
                actual = device.EnergyResult(*(np.concatenate(parts).reshape(-1, parts[0].shape[2])[:data.nenv]
                                               for parts in zip(*chunks, strict=True)))
        np.testing.assert_array_equal(data.qvel, old_velocity)
        np.testing.assert_array_equal(data.energy, old_energy)
        _check(actual, reference)
        return actual

    return evaluate


def _dense(nenv):
    rng = np.random.default_rng(191)

    def sample(*shape):
        return rng.uniform(-1, 1, (nenv, *shape)).astype(np.float32)

    base = sample(3, 3)
    enabled = sample(5) > -.75
    enabled[::11] = False
    energy = np.abs(sample(3)) * .04
    energy[1::4, 0] = 0
    return dict(inertia=base @ base.transpose(0, 2, 1) + np.eye(3, dtype=np.float32) * 2,
                actuator_moment=sample(5, 3), actuator_length=sample(5), qvel=sample(3), target_length=sample(5),
                target_velocity=sample(5), kp=2 + sample(5), kd=1 + sample(5), timestep=.06 + .03 * sample(),
                group_slots=[[3, 0], [1, 2], [-1, -1]], energy=energy, capacity=.1, regen_limit=.015,
                enabled=enabled, qfrc_applied=sample(3))


@pytest.mark.parametrize(('nenv', 'group'), [(7, 1), (129, 1), (129, 2)])
def test_coupled(run, nenv, group):
    case = _dense(nenv)
    result = run(case, group)
    np.testing.assert_array_equal(result.energy[:, 2], case['energy'][:, 2])
    np.testing.assert_array_equal(result.scale[:, 2], 1)
    np.testing.assert_array_equal(result.actuator_force[:, 4], 0)
    np.testing.assert_array_equal(result.actuator_force[~case['enabled']], 0)
    assert np.any((result.scale > 0) & (result.scale < 1))
    assert np.any(result.dissipated > 0)


def _unit(velocity, targets, energy, limit=0):
    count = len(targets)
    return dict(inertia=np.ones((1, 1, 1), np.float32), actuator_moment=np.ones((1, count, 1), np.float32),
                actuator_length=0, qvel=[[velocity]], target_length=0, target_velocity=targets, kp=0, kd=1,
                timestep=1, group_slots=[list(range(count))], energy=energy, capacity=1, regen_limit=limit)


def test_reversal(run):
    result = run(_unit(0, [3, 0, 1], .5, 1))
    np.testing.assert_array_equal(result.predicted_work, [[2, -1, 0]])
    np.testing.assert_array_equal(result.actual_work, [[-.25, .5, 0]])
    np.testing.assert_array_equal(result.spent, .5)
    np.testing.assert_array_equal(result.energy, .25)


def test_history(run):
    case = _unit(0, [2], 1, 1)
    for target, speed, balance in [(2, 1, 0), (3, 1, 0), (0, .5, .25), (1.5, .75, .0625)]:
        case['target_velocity'] = target
        result = run(case)
        np.testing.assert_array_equal(result.qvel, speed)
        np.testing.assert_array_equal(result.energy, balance)
        case.update(qvel=result.qvel, energy=result.energy)


def test_braking_limits(run):
    case = _unit(2, [0], [[0], [0], [.875], [0]], [[0], [.25], [2], [2]])
    for name in ('inertia', 'actuator_moment', 'qvel'):
        case[name] = np.repeat(case[name], 4, axis=0)
    result = run(case)
    np.testing.assert_array_equal(result.recovered[:, 0], [0, .25, .125, 1])
    np.testing.assert_array_equal(result.dissipated[:, 0], [1, .75, .875, 0])


def test_runtime_regroup(run):
    case = _dense(7)
    before = run(case)
    case['group_slots'] = [[-1, 2], [4, 0], [3, -1]]
    after = run(case)
    np.testing.assert_array_equal(after.actuator_force[:, 1], 0)
    assert np.any(after.actuator_force[:, 4] != 0)
    assert np.any(before.qvel != after.qvel)
