"""Real simulator and trn2 compiler simulation against the float32 batch reference, and scalar compliance and
independent mixed load/length/force equations for the reference.
"""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.core.actuator_parallel_elastic import reference as numpy_ref
from neuron_sim.actuation.core.actuator_parallel_elastic import reference as parallel
from tests.support import compiled


def _shared(nenv):
    rng = np.random.default_rng(132 + nenv)
    mass = np.tile(np.array([[2, .25], [.25, 1.5]], 'f'), (nenv, 1, 1))
    mass[:, 0, 0] += rng.uniform(0, 1, nenv)
    return dict(inertia=mass, actuator_moment=rng.uniform(-1, 1, (nenv, 3, 2)),
                qvel=rng.uniform(-1, 1, (nenv, 2)), actuator_length=rng.uniform(-.5, .5, (nenv, 3)),
                ctrl=rng.uniform(-3, 3, (nenv, 3)), stiffness=rng.uniform(0, 5, (nenv, 3)),
                timestep=rng.uniform(.02, .25, nenv), rest_length=[.125, .25, 0],
                preload=rng.uniform(-.125, .375, (nenv, 3)), force_min=[-1, -2, -.5], force_max=1.25,
                enabled=rng.random((nenv, 3)) > .3, qfrc_applied=rng.uniform(-2, 2, (nenv, 2)))


def _steps(case):
    if case.startswith('shared'):
        yield _shared(int(case.split('-')[1]))
        return
    base = dict(inertia=np.ones((1, 1, 1), 'f'), actuator_moment=[[[1]]], qvel=[[1]], actuator_length=.5,
                ctrl=8, stiffness=4, timestep=.5, force_max=2)
    if case == 'reengage':
        yield base | dict(qvel=[[-2]], actuator_length=.25, ctrl=0, timestep=.25)
        yield base | dict(actuator_moment=[[[-1.5]]], preload=.375, enabled=False, timestep=.125)
        yield base | dict(actuator_moment=[[[.5]]], preload=-.125, stiffness=0, timestep=.125)
        return
    changes = {
        'backdrive': dict(actuator_length=-1, qfrc_applied=-6),
        'unload': dict(actuator_length=.75, qfrc_applied=-6),
        'disabled': dict(enabled=False, preload=.25, force_min=1),
        'lower': dict(ctrl=-9, force_min=-2, actuator_moment=[[[-2]]]),
        'zero-time': dict(timestep=0, preload=.25),
        'release': dict(actuator_moment=[[[1], [1]]], qvel=[[0]], actuator_length=[[1, 2]], ctrl=0,
                        stiffness=[8, 3], timestep=1),
        'tied': dict(actuator_moment=[[[1], [1]]], qvel=[[0]], actuator_length=.5, ctrl=0),
        'work': dict(actuator_moment=[[[1], [-1]]], actuator_length=[[.25, .5]], ctrl=[4, 2],
                     timestep=.25, force_max=5, qfrc_applied=-1),
    }
    yield base | changes[case]


def _compiled(inputs, folder):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.core.actuator_parallel_elastic import kernel

    compiler = compiled.fresh()
    data = kernel._prepare(**inputs)
    program = kernel.build(nv=data.qvel.shape[1], nu=data.ctrl.shape[1])
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(program.batches(data)):
        target = folder / str(index)
        target.mkdir(parents=True)
        neff, result = compiler.compile_trn2(program.function, *args, artifacts_dir=str(target), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        counts = compiler.instruction_counts(str(target))
        assert counts['TENSOR_TENSOR'] > 0 and counts['TENSOR_REDUCE'] > 0 and counts['ACTIVATE'] > 0
        batches.append(result)
    assert len(batches) == (data.nenv + 127) // 128
    return kernel._collect(data, batches)


def _check(actual, expected, inputs):
    assert actual._fields == expected._fields
    moment = np.asarray(inputs['actuator_moment'], 'f').astype(float)
    dt = np.asarray(inputs['timestep'], 'f').astype(float).reshape(-1)
    scales = dict(actuator_velocity=abs(moment * expected.qvel[:, None, :]).sum(axis=2),
                  actuator_force=abs(expected.active_force) + abs(expected.spring_force),
                  qfrc_actuator=abs(moment * expected.actuator_force[..., None]).sum(axis=1),
                  load_work=dt * (abs(expected.active_power) + abs(expected.spring_power)).sum(axis=1))
    worst = (0., '', 0)
    for name in expected._fields:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        assert np.isfinite(got).all() and np.isfinite(ref).all()
        diff = abs(got.astype(float) - ref)
        ratios = diff / (16 * np.finfo('f').eps * (1 + scales.get(name, abs(ref))))
        env = int(np.unravel_index(ratios.argmax(), ratios.shape)[0])
        worst = max(worst, (float(ratios.max()), name, env))
        assert ratios.max() <= 1, (name, env, got[env], ref[env], ratios.max())
    np.testing.assert_array_equal(actual.active_force, expected.active_force)
    for name in ('spring_force', 'elastic_energy', 'spring_power'):
        np.testing.assert_array_equal(getattr(actual, name)[expected.spring_force == 0], 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['backdrive', 'unload', 'disabled', 'lower', 'zero-time', 'release', 'tied', 'work',
                                  'reengage', 'shared-1', 'shared-7', 'shared-129'])
def test_response(level, case, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.core.actuator_parallel_elastic import kernel

    actual = None
    for index, inputs in enumerate(_steps(case)):
        if actual is not None:
            inputs.update(qvel=actual.qvel, actuator_length=actual.actuator_length)
        expected = numpy_ref.step(**inputs)
        if level == 'nki':
            with _testing.simulator_only():
                actual = kernel.step(**inputs)
        else:
            actual = _compiled(inputs, tmp_path / str(index))
        _check(actual, expected, inputs)
        if case == 'reengage':
            assert (actual.spring_force.item() < 0) == (index == 1)
        if case in ('backdrive', 'unload'):
            assert actual.regen_work.item() > 0 and actual.drive_work.item() == 0
        if case == 'unload':
            assert actual.spring_power.item() > 0 and 0 < actual.elastic_energy.item() < .5 * 4 * .75**2
        if case == 'zero-time':
            np.testing.assert_array_equal(actual.qvel, inputs['qvel'])
            np.testing.assert_array_equal(actual.actuator_length, inputs['actuator_length'])
            np.testing.assert_array_equal(actual[-3:], 0)
        if case == 'release':
            assert actual.spring_force[0, 0] == 0 and actual.spring_force[0, 1] < 0


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(result, velocity, length, moment, active, spring, extension, dt):
    dtype = result.qvel.dtype
    ratios = []

    def compare(actual, expected, scale=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
        assert ratio <= 1, (ratio, actual, expected)
        ratios.append(ratio)

    speed = np.einsum('eij,ej->ei', moment, velocity)
    contributions = moment * (active + spring)[..., None]
    load = contributions.sum(axis=1)
    compare(result.qvel, velocity)
    compare(result.actuator_length, length)
    compare(result.actuator_velocity, speed, np.abs(moment * velocity[:, None, :]).sum(axis=2))
    compare(result.active_force, active)
    np.testing.assert_array_equal(result.active_force, active)
    compare(result.spring_force, spring)
    compare(result.actuator_force, active + spring, np.abs(active) + np.abs(spring))
    compare(result.qfrc_actuator, load, np.abs(contributions).sum(axis=1))
    compare(result.elastic_energy, -spring * extension / 2)
    compare(result.active_power, active * speed)
    compare(result.spring_power, spring * speed)
    motor_work = (active * speed) * np.asarray(dt).reshape(-1, 1)
    compare(result.drive_work, np.where(motor_work > 0, motor_work, 0).sum(axis=1))
    compare(result.regen_work, np.where(motor_work < 0, -motor_work, 0).sum(axis=1))
    compare(result.load_work, dt * (load * velocity).sum(axis=1), dt * np.abs(load * velocity).sum(axis=1))
    for field in (result.spring_force, result.elastic_energy, result.spring_power):
        np.testing.assert_array_equal(field[spring == 0], 0)


@pytest.mark.parametrize('gear, initial, speed, command, applied, enabled, stiffness', [
    (1, 0, 0, 0, 0, True, 8),
    (1, -1, 0, 1, 0, True, 8),
    (1, -0.5, 2, 1, 0, True, 8),
    (1, 0.25, -3, 1, 0, True, 8),
    (-2, 0.5, 0, 9, 0, True, 8),
    (2, 0.5, 0, -9, 0, True, 8),
    (1, 0.5, 0, 9, 0, False, 8),
    (-1, 0, 1, 2, 4, True, 0),
    (1, -1, 0, 2, -12, True, 8),
    (0, 1, 2, -1, 0, True, 8),
    (1, -0.25, 0, 0, 0, True, 8),
    (1, 0, 0, 2, 0, True, 8),
])
def test_single_axis(dtype, gear, initial, speed, command, applied, enabled, stiffness):
    mass, dt = 2, 0.25
    moment = np.array([[[gear]]], dtype)
    active = min(max(command, -1), 2) if enabled else 0
    free = speed + dt * (applied + gear * active) / mass
    extension = max(0, initial + 0.25 + dt * gear * free) / (1 + stiffness * (dt * gear)**2 / mass)
    spring = -stiffness * extension
    velocity = free + dt * gear * spring / mass
    result = parallel.step(np.array([[[mass]]], dtype), moment, [[speed]], initial, command, stiffness, dt,
                           preload=0.25, enabled=enabled, force_min=-1 if enabled else 1, force_max=2,
                           qfrc_applied=applied)
    assert result.qvel.dtype == dtype
    values = [np.array([[value]], float) for value in
              (velocity, initial + dt * gear * velocity, active, spring, extension)]
    _reference_check(result, *values[:2], moment.astype(float), *values[2:], dt)
    if gear == 0 or velocity == 0:
        assert result.load_work.item() == 0


def _joint(mass, moment, old, length, active, stiffness, offset, external, dt):
    nu, nv = moment.shape
    identity = np.eye(nu)
    for taut in product((False, True), repeat=nu):
        gain = np.diag(stiffness * taut)
        matrix = np.block([
            [mass, np.zeros((nv, nu)), -dt * moment.T],
            [-dt * moment, identity, np.zeros((nu, nu))],
            [np.zeros((nu, nv)), gain, identity],
        ])
        rhs = np.concatenate([mass @ old + dt * (external + moment.T @ active), length, -gain @ offset])
        velocity, end, spring = np.split(np.linalg.solve(matrix, rhs), [nv, nv + nu])
        if np.array_equal(end + offset > 0, taut):
            return velocity, end, spring, np.maximum(end + offset, 0)
    raise AssertionError('no consistent spring configuration')


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_load(dtype, nenv):
    rng = np.random.default_rng(320)
    mass = np.tile(np.array([[2, 0.25], [0.25, 1.5]], dtype), (nenv, 1, 1))
    mass[:, 0, 0] += rng.uniform(0, 1, nenv)
    moment = np.tile(np.array([[1, -0.5], [-1, 1], [1, -0.5]], dtype), (nenv, 1, 1))
    moment[1::2] *= -1
    old = rng.uniform(-1, 1, (nenv, 2)).astype(dtype)
    external = rng.uniform(-2, 2, (nenv, 2)).astype(dtype)
    length = rng.uniform(-0.25, 0.5, (nenv, 3)).astype(dtype)
    ctrl = rng.uniform(-3, 3, (nenv, 3)).astype(dtype)
    enabled = rng.random(ctrl.shape) > 0.25
    dt = rng.uniform(0.02, 0.25, nenv).astype(dtype)
    stiffness = np.array([2, 4, 3], dtype)
    rest = np.array([0.25, 0.125, 0], dtype)
    preload = np.array([0.125, 0.25, 0], dtype)
    inputs = mass, moment, old, length, ctrl, stiffness, dt
    before = [value.copy() for value in inputs]
    result = parallel.step(*inputs, enabled=enabled, rest_length=rest, preload=preload,
                           force_min=-1, force_max=1.5, qfrc_applied=external)
    for value, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(value, original)
    assert result.qvel.dtype == dtype
    active = np.minimum(1.5, np.maximum(-1, ctrl.astype(float))) * enabled
    rows = [_joint(*(value[env].astype(float) for value in (mass, moment, old, length, active)),
                   stiffness.astype(float), (preload - rest).astype(float), external[env].astype(float), float(dt[env]))
            for env in range(nenv)]
    velocity, end, spring, extension = map(np.stack, zip(*rows, strict=True))
    _reference_check(result, velocity, end, moment.astype(float), active, spring, extension, dt.astype(float))


def test_work_counted_once(dtype):
    result = parallel.step(np.array([[[1]]], dtype), [[[1], [-1]]], [[1]], [[0.25, 0.5]],
                           [4, 2], [4, 4], 0.25, qfrc_applied=-1)
    np.testing.assert_array_equal(result.active_power, [[4, -2]])
    np.testing.assert_array_equal(result.spring_power, [[-2, 1]])
    np.testing.assert_array_equal(result.elastic_energy, [[0.5, 0.125]])
    np.testing.assert_array_equal(result.drive_work, [1])
    np.testing.assert_array_equal(result.regen_work, [0.5])
    np.testing.assert_array_equal(result.load_work, [0.25])


def test_external_load_reverses_motor(dtype):
    result = parallel.step(np.array([[[1]]], dtype), [[[1]]], [[1]], -1, 8, 4, 0.5,
                           force_max=2, qfrc_applied=-6)
    np.testing.assert_array_equal(result.qvel, [[-1]])
    np.testing.assert_array_equal(result.drive_work, [0])
    np.testing.assert_array_equal(result.regen_work, [1])
    np.testing.assert_array_equal(result.load_work, [-1])


def test_coupling_releases_spring(dtype):
    result = parallel.step(np.array([[[1]]], dtype), [[[1], [1]]], [[0]], [[1, 2]], 0, [8, 3], 1)
    np.testing.assert_array_equal(result.spring_force, [[0, -1.5]])
    np.testing.assert_array_equal(result.qvel, [[-1.5]])
    np.testing.assert_array_equal(result.elastic_energy, [[0, 0.375]])


def test_carry_length_without_reapplying_preload(dtype):
    mass = np.array([[[1]]], dtype)
    velocity, length = [[0]], [[0]]
    for dt in (0, 0.5, 0.5):
        result = parallel.step(mass, [[[1]]], velocity, length, 1, 4, dt, preload=0.25)
        velocity, length = result.qvel, result.actuator_length
        np.testing.assert_array_equal(velocity, [[0]])
        np.testing.assert_array_equal(length, [[0]])
        np.testing.assert_array_equal(result.elastic_energy, [[0.125]])


@pytest.mark.parametrize('change', [dict(stiffness=-1), dict(timestep=-1), dict(enabled=1),
                                    dict(force_min=2, force_max=1), dict(preload=np.nan),
                                    dict(inertia=[[[-1.0]]]), dict(actuator_moment=[[1]])])
def test_invalid(change):
    inputs = dict(inertia=[[[1.0]]], actuator_moment=[[[1]]], qvel=[[0]], actuator_length=0,
                  ctrl=1, stiffness=2, timestep=0.1)
    with pytest.raises(ValueError):
        parallel.step(**(inputs | change))
