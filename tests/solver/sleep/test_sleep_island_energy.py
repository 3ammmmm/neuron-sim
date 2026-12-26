"""Exercise the same runtime sleep-island frames at both CPU verification levels.

Then world-inertia and closed-form checks for sleep activity.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.launcher import run_segment
from neuron_sim.solver.sleep.sleep_island_energy.reference import SleepEnergy, run
from neuron_sim.types import Model, Option, make_data_class
from tests.support import compiled

BOUND = 16 * np.finfo(np.float32).eps


def _frame(case, nenv, count):
    from neuron_sim.solver.sleep.sleep_island_energy import kernel

    Frame = make_data_class((*kernel.BINDING.reads, *SleepEnergy._fields))
    shape = (nenv, count)
    labels = np.broadcast_to(np.arange(count, dtype=np.int32), shape).copy()
    mass = np.ones(shape, np.float32)
    velocity = np.zeros((*shape, 3), np.float32)
    omega = np.zeros_like(velocity)
    inertia = np.ones_like(velocity)
    quat = np.zeros((*shape, 4), np.float32)
    quat[..., 0] = 1
    mean = np.ones(nenv, np.float32)
    peak = np.full(nenv, np.inf, np.float32)
    kinematic = np.zeros(shape, bool)
    if case == 'pure_rotation':
        omega[..., 0] = 2
        inertia[:] = [2, 3, 4]
        quat[:] = [.5, .5, .5, .5]
        mean[:] = 6
    elif case in ('weighted', 'peak_only'):
        labels[:] = [4, 1, 4, 1, 4, 5]
        mass[:] = [1, 3, 16, 5, 2, .25]
        velocity[..., 0] = [4, 1, 0, 2, 0, 0]
        if case == 'peak_only':
            mean[:] = np.inf
            peak[:] = 3
    elif case == 'excluded':
        labels[:] = [-1, 0, 1, 3, 3, 5]
        mass[:, 1] = 0
        kinematic[:, [2, 4]] = True
        velocity[:, [0, 1, 2, 4]] = np.nan
        omega[:, [0, 1, 2, 4]] = np.nan
    elif case == 'empty':
        labels.fill(-1)
        omega.fill(10)
    elif case == 'regroup':
        velocity[..., 2] = np.arange(count) / 2
    elif case == 'different_islands':
        labels[:] = (labels + np.arange(nenv)[:, None]) % count
        labels[:, 1::2] = labels[:, ::2]
        velocity[..., 1] = np.arange(count)
        mean[:] = np.arange(nenv) + .25
    elif case == 'world_inertia':
        rng = np.random.default_rng(129)
        labels[:] = rng.integers(-1, count, shape)
        mass[:] = rng.uniform(.125, 8, shape)
        inertia[:] = rng.uniform(.1, 6, inertia.shape)
        velocity[:] = rng.normal(size=velocity.shape)
        omega[:] = rng.normal(size=omega.shape)
        quat[:] = rng.normal(size=quat.shape)
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        kinematic[:] = rng.random(shape) < .15
        mean[:] = rng.uniform(.5, 5, nenv)
        peak[:] = rng.uniform(1, 8, nenv)
        labels[-1] = 0
        kinematic[-1] = False
        velocity[-1] = [1, 0, 0]
        omega[-1] = 0
        mean[-1] = .5
    else:
        raise ValueError(case)
    stale = {name: np.full(shape, 99, np.float32) for name in SleepEnergy._fields[:-1]}
    return Frame(nenv, np.float32, labels, mass, velocity, omega, inertia, quat, mean, peak, kinematic,
                 **stale, candidate=np.ones(shape, bool))


def _compiled(program, frame, folder):
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(program.batches(frame)):
        target = folder / str(index)
        target.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(target), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    fields = {}
    for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
        field = np.concatenate(parts).reshape(-1, frame.mass.shape[1])[:frame.nenv]
        fields[name] = field.astype(bool) if name == 'candidate' else field
    return frame.replace(**fields)


def _compare(frame, result):
    from neuron_sim.solver.sleep.sleep_island_energy import kernel

    expected = run(**{name: getattr(frame, name) for name in kernel.BINDING.reads})
    worst = 0.
    for name, reference in zip(expected._fields[:-1], expected[:-1], strict=True):
        actual = getattr(result, name)
        assert actual.dtype == np.float32 and actual.shape == reference.shape
        np.testing.assert_array_equal(actual[reference == 0], 0)
        target = reference.astype(float)
        ratio = np.abs(actual - target) / (BOUND * (np.abs(target) + 1))
        assert ratio.max() <= 1, (name, ratio.max())
        worst = max(worst, ratio.max())
    near = np.zeros_like(expected.candidate)
    for value, limit in ((expected.activity, frame.activity_threshold),
                         (expected.max_activity, frame.max_activity_threshold)):
        threshold = limit[:, None].astype(float)
        near |= np.abs(value - threshold) < BOUND * (np.abs(threshold) + 1)
    assert near.mean() <= .01
    assert result.candidate.dtype == np.bool_
    np.testing.assert_array_equal(result.candidate, expected.candidate, strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,count', [
    ('pure_rotation', 1, 1), ('weighted', 1, 6), ('peak_only', 1, 6), ('excluded', 7, 6),
    ('empty', 1, 6), ('different_islands', 64, 6), ('regroup', 7, 6), ('world_inertia', 129, 13),
])
def test_sleep_energy(level, case, nenv, count, tmp_path):
    from neuron_sim.solver.sleep.sleep_island_energy import kernel
    from tests.support.kernel_contract_checks import simulator_only

    model = Model(Option(), {'nbody': count}, {}, {}, np.float32)
    program = kernel.build(model)
    assert program.writes == SleepEnergy._fields
    frame = _frame(case, nenv, count)
    for step in range(2 if case == 'regroup' else 1):
        if step:
            labels = np.full_like(frame.body_island, 2)
            labels[::2, ::2] = 4
            frame = frame.replace(body_island=labels)
        if level == 'nki':
            with simulator_only():
                result = run_segment(model, frame, program.segment, device='sim')
        else:
            result = _compiled(program, frame, tmp_path / str(step))
        _compare(frame, result)
        frame = result
        if case == 'pure_rotation':
            assert result.rotational.item() == result.island_energy.item() == 8
            assert not result.candidate.item()


def _rest(dtype, labels):
    labels = np.array(labels, np.int32)
    vectors = np.zeros((*labels.shape, 3), dtype)
    quat = np.zeros((*labels.shape, 4), dtype)
    quat[..., 0] = 1
    return dict(body_island=labels, velocity=vectors, omega=vectors.copy(), xquat=quat,
                mass=np.ones(labels.shape, dtype), inertia=np.ones_like(vectors), activity_threshold=1.)


def _reference(body_island, mass, velocity, omega, inertia, xquat, kinematic,
               activity_threshold, max_activity_threshold):
    shape = body_island.shape
    linear, spin, weights, total, mean, peak = np.zeros((6, *shape))
    candidate = np.zeros(shape, bool)
    for env, labels in enumerate(body_island):
        for island in range(len(labels)):
            members = [body for body, label in enumerate(labels)
                       if label == island and not kinematic[env, body] and mass[env, body] > 0]
            if not members:
                continue
            energies = []
            for body in members:
                index = (env, body)
                matrix = np.empty(9)
                mujoco.mju_quat2Mat(matrix, xquat[index].astype(float))
                rotation = matrix.reshape(3, 3)
                world = rotation @ np.diag(inertia[index]) @ rotation.T
                speed = velocity[index].astype(float)
                angular = omega[index].astype(float)
                linear[index] = float(mass[index]) * (speed @ speed) / 2
                spin[index] = angular @ world @ angular / 2
                energies.append(linear[index] + spin[index])
            masses = mass[env, members].astype(float)
            slot = (env, island)
            weights[slot] = sum(masses)
            total[slot] = sum(energies)
            mean[slot] = total[slot] / weights[slot]
            peak[slot] = max(energies / masses)
            candidate[slot] = mean[slot] <= activity_threshold[env] and peak[slot] <= max_activity_threshold[env]
    return linear, spin, weights, total, mean, peak, candidate


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_world_inertia(dtype, nenv):
    rng = np.random.default_rng(2901)
    shape = (nenv, 13)
    inputs = _rest(dtype, rng.integers(-1, 6, shape))
    quat = rng.normal(size=(*shape, 4))
    inputs['xquat'][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    for name in ('velocity', 'omega'):
        inputs[name][:] = rng.normal(size=(*shape, 3))
    inputs['inertia'][:] = rng.uniform(1, 2, (*shape, 3))
    inputs['mass'][:] = rng.uniform(0.125, 8, shape)
    inputs['mass'][:, 1] = 0
    inputs.update(kinematic=rng.random(shape) < 0.2, activity_threshold=rng.uniform(1, 4, nenv).astype(dtype),
                  max_activity_threshold=rng.uniform(2, 8, nenv).astype(dtype))
    before = {name: value.copy() for name, value in inputs.items()}
    expected = _reference(**inputs)
    actual = run(**inputs)
    for name, value in before.items():
        np.testing.assert_array_equal(inputs[name], value)
    worst = 0.
    for result, target in zip(actual[:-1], expected[:-1], strict=True):
        assert result.dtype == dtype and result.shape == shape
        np.testing.assert_array_equal(result[target == 0], 0)
        ratio = abs(result - target) / ((abs(target) + 1) * 16 * np.finfo(dtype).eps)
        assert ratio.max() <= 1
        worst = max(worst, ratio.max())
    near = np.zeros(shape, bool)
    for field, key in zip(expected[4:6], ('activity_threshold', 'max_activity_threshold'), strict=True):
        limit = inputs[key][:, None].astype(float)
        near |= abs(field - limit) < 16 * np.finfo(dtype).eps * (abs(limit) + 1)
    assert near.mean() <= 0.01
    np.testing.assert_array_equal(actual.candidate, expected[-1], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('quat,energy', [([1, 0, 0, 0], 4), ([.5, .5, .5, .5], 8), ([-.5, -.5, -.5, -.5], 8)])
def test_pure_rotation(dtype, quat, energy):
    inputs = _rest(dtype, [[0]])
    inputs['xquat'][:] = quat
    inputs['inertia'][:] = [2, 3, 4]
    inputs['omega'][:] = [2, 0, 0]
    result = run(**inputs)
    np.testing.assert_array_equal(result.translational, [[0]])
    for field in (result.rotational, result.island_energy, result.activity, result.max_activity):
        np.testing.assert_array_equal(field, [[energy]])
    assert not result.candidate.item()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_uniform_translation(dtype):
    inputs = _rest(dtype, [[2, 2, 2]])
    inputs.update(mass=np.array([1, 3, 16], dtype), activity_threshold=13)
    inputs['velocity'][:] = [3, -4, 0]
    result = run(**inputs)
    np.testing.assert_array_equal(result.translational, [[12.5, 37.5, 200]])
    np.testing.assert_array_equal(result.rotational, 0)
    np.testing.assert_array_equal(result.island_mass, [[0, 0, 20]])
    np.testing.assert_array_equal(result.island_energy, [[0, 0, 250]])
    np.testing.assert_array_equal(result.activity, [[0, 0, 12.5]])
    np.testing.assert_array_equal(result.max_activity, [[0, 0, 12.5]])
    np.testing.assert_array_equal(result.candidate, [[False, False, True]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_light_spinner_and_policy(dtype):
    inputs = _rest(dtype, [[0, 0]] * 3)
    inputs.update(mass=np.array([127, 1], dtype), inertia=np.array([2, 2, 2], dtype),
                  activity_threshold=[1, 1, 0.25], max_activity_threshold=[63, 65, 65])
    inputs['omega'][:, 1, 2] = 8
    result = run(**inputs)
    np.testing.assert_array_equal(result.activity, [[0.5, 0]] * 3)
    np.testing.assert_array_equal(result.max_activity, [[64, 0]] * 3)
    np.testing.assert_array_equal(result.candidate, [[False, False], [True, False], [False, False]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_excluded_and_empty_slots(dtype):
    inputs = _rest(dtype, [[0, 0, 1, 2, -1]])
    inputs['mass'][0, 2] = 0
    inputs['kinematic'] = [False, True, False, True, False]
    for name in ('velocity', 'omega', 'xquat', 'inertia'):
        inputs[name][:, 1:] = np.nan
    with np.errstate(all='raise'):
        result = run(**inputs)
    np.testing.assert_array_equal(result.island_mass, [[1, 0, 0, 0, 0]])
    for field in (result.translational, result.rotational, result.island_energy, result.activity, result.max_activity):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.candidate, [[True, False, False, False, False]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reassignment(dtype):
    inputs = _rest(dtype, [[0, 0, 1]])
    inputs['velocity'][0, 0, 0] = 4
    inputs['omega'][0, 2, 1] = 1
    for labels, energy, candidate in [([0, 0, 1], [8, 0.5, 0], [False, True, False]),
                                      ([2, 0, 0], [0.5, 0, 8], [True, False, False]),
                                      ([2, 1, 0], [0.5, 0, 8], [True, True, False])]:
        inputs['body_island'][:] = labels
        result = run(**inputs)
        np.testing.assert_array_equal(result.island_energy, [energy])
        np.testing.assert_array_equal(result.candidate, [candidate])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_inclusive_threshold(dtype):
    inputs = _rest(dtype, [[0]] * 129)
    speed = np.arange(129, dtype=float) / 64
    inputs['velocity'][:, 0, 0] = speed
    inputs['activity_threshold'] = 0.5
    result = run(**inputs, max_activity_threshold=0.5)
    near = abs(speed**2 / 2 - 0.5) < 16 * np.finfo(dtype).eps * 1.5
    assert near.sum() == 1
    np.testing.assert_array_equal(result.candidate[:, 0], speed <= 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_bodies(dtype):
    result = run(**_rest(dtype, [[], []]))
    assert all(field.shape == (2, 0) for field in result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('label', [-2, 1])
def test_invalid_label(dtype, label):
    with pytest.raises(ValueError, match='island index'):
        run(**_rest(dtype, [[label]]))
