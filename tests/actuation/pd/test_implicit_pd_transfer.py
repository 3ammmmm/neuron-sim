"""Closed-form transfer trajectories and independent end-state block equations.

Compare independent NumPy reference and physical output histories across repeated launches.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.implicit_pd_transfer import reference as implicit_pd_transfer
from neuron_sim.actuation.pd.implicit_pd_transfer import reference as numpy_ref


def _reference_check(result, expected, dtype):
    np.testing.assert_array_equal(result.active, expected[0], strict=True)
    ratios = []
    for actual, reference in zip(result[1:], expected[1:], strict=True):
        reference = np.asarray(reference, dtype=float)
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
        ratios.append(np.max(np.abs(actual.astype(float) - reference) / bound))
    assert np.all(np.array(ratios) <= 1)
    idle = ~result.active
    np.testing.assert_array_equal(result.act[idle], result.initial_act[idle])
    offline = idle.all(axis=-1)
    np.testing.assert_array_equal(result.unlimited_force[offline], 0)
    np.testing.assert_array_equal(result.actuator_force[offline], 0)


def _reference_axis(dtype, **overrides):
    inputs = dict(inertia=np.array([[[4]]], dtype), actuator_moment=[[[-2]]], actuator_length=0,
                  actuator_velocity=0, target_length=2, target_velocity=0, kp=8, kd=2, timestep=0.25,
                  available=[True, True], active=[True, False], gain=[2, 1], derating=[1, 0.5],
                  act=[1, -7], previous_force=2, tau=[0.25, 0.5], qfrc_applied=2)
    return inputs | overrides


def _advance(inputs, result, **changes):
    inputs.update(active=result.active, act=result.act, previous_force=result.actuator_force, **changes)
    return implicit_pd_transfer.step(**inputs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('primary,gain,derating,tau,kp,kd', [
    (True, 2, 1, 0.25, 8, 2), (False, 2, 1, 0.5, 8, 2), (True, 0, 1, 0.5, 8, 2),
    (True, 2, 0, 0.5, 8, 2), (True, 2, 0.25, 0, 8, 2), (True, 2, 0.75, 0.25, 0, 0),
    (False, 2, 1, 0, 0, 2), (False, 2, 1, 0.25, 8, 0),
])
def test_single_axis(dtype, primary, gain, derating, tau, kp, kd):
    """16 dv = 2 - 2 force; end velocity = -2 dv."""
    inputs = _reference_axis(dtype, available=[primary, True], gain=[gain, 1], derating=[derating, 0.5],
                             tau=tau, kp=kp, kd=kd)
    result = implicit_pd_transfer.step(**inputs)
    main = primary and gain * derating > 0
    scale = gain * derating if main else 0.5
    start = [1, -7] if main else [1, 4]
    retained = math.exp(-0.25 / tau) if tau else 0
    slope = kd + kp / 4
    activation = (retained * start[0 if main else 1] + (1 - retained) * (2 * kp + slope / 4)) / (
        1 + (1 - retained) * slope * scale / 4)
    force = activation * scale
    final = [activation, -7] if main else [1, activation]
    _reference_check(result, ([[[main, not main]]], [[start]], [[final]], [[force]], [[force]],
                              [[-2 * force]], [[(2 - 2 * force) / 16]]), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_actual_not_target_on_interrupted_transfer(dtype):
    inputs = _reference_axis(dtype, tau=0, act_max=[1, 5], rate_down=[1, 2])
    first = implicit_pd_transfer.step(**inputs)
    assert first.unlimited_force.item() > 5
    np.testing.assert_array_equal(first.actuator_force, [[2]])
    backup = _advance(inputs, first, available=[False, True], target_length=-3)
    np.testing.assert_array_equal(backup.initial_act, [[[1, 4]]])
    np.testing.assert_array_equal(backup.act, [[[1, 3.5]]])
    np.testing.assert_array_equal(backup.actuator_force, [[1.75]])
    restored = _advance(inputs, backup, available=True)
    np.testing.assert_array_equal(restored.initial_act, [[[0.875, 3.5]]])
    np.testing.assert_array_equal(restored.act, [[[0.625, 3.5]]])
    interrupted = _advance(inputs, restored, available=[False, True])
    np.testing.assert_array_equal(interrupted.initial_act, [[[0.625, 2.5]]])
    np.testing.assert_array_equal(interrupted.actuator_force, [[1]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_backup_capacity_at_switch(dtype, sign):
    inputs = _reference_axis(dtype, available=[False, True], previous_force=2 * sign, act=[sign, 0],
                             act_min=[-3, -2], act_max=[3, 2], target_length=4 * sign)
    result = implicit_pd_transfer.step(**inputs)
    assert result.unlimited_force.item() * sign > 1
    np.testing.assert_array_equal(result.initial_act, [[[sign, 2 * sign]]])
    np.testing.assert_array_equal(result.act, result.initial_act)
    np.testing.assert_array_equal(result.actuator_force, [[sign]])
    np.testing.assert_array_equal(result.delta_qvel, [[(2 - 2 * sign) / 16]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_continuous_derating_then_failure(dtype):
    inputs = _reference_axis(dtype, rate_up=0, rate_down=0)
    for fraction in (1, 0.75, 0.5, 0.25, 0):
        inputs['derating'] = [fraction, 0.5]
        result = implicit_pd_transfer.step(**inputs)
        np.testing.assert_array_equal(result.active, [[[fraction > 0, fraction == 0]]])
        np.testing.assert_array_equal(result.act, [[[1, -7 if fraction else 1]]])
        np.testing.assert_array_equal(result.actuator_force, [[2 * fraction if fraction else 0.5]])
        inputs.update(active=result.active, act=result.act, previous_force=result.actuator_force)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('failure', [dict(available=False), dict(gain=0), dict(derating=0)])
def test_outage_and_recovery(dtype, failure):
    inputs = _reference_axis(dtype, rate_up=1, **failure)
    with np.errstate(divide='raise', invalid='raise'):
        lost = implicit_pd_transfer.step(**inputs)
        held = _advance(inputs, lost)
        recovered = _advance(inputs, held, gain=[2, 1], derating=1, available=True)
    for result in (lost, held):
        assert not result.active.any()
        np.testing.assert_array_equal(result.act, [[[1, -7]]])
        np.testing.assert_array_equal(result.actuator_force, 0)
        np.testing.assert_array_equal(result.qfrc_actuator, 0)
        np.testing.assert_array_equal(result.delta_qvel, [[0.125]])
    np.testing.assert_array_equal(recovered.initial_act, [[[0, -7]]])
    np.testing.assert_array_equal(recovered.actuator_force, [[0.5]])


def _dense(inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
           kp, kd, timestep, available, derating, gain, act, active, previous_force, tau, act_min, act_max,
           rate_up, rate_down, qfrc_applied):
    nu, nv = actuator_moment.shape
    selected = np.zeros_like(active, dtype=bool)
    start = act.copy()
    memory = np.zeros(nu)
    weight = np.zeros(nu)
    for load in range(nu):
        for drive in range(2):
            slot = load, drive
            scale = gain[slot] * derating[slot]
            if not available[slot] or not scale:
                continue
            selected[slot] = True
            value = act[slot] if active[slot] else previous_force[load] / scale
            start[slot] = min(act_max[slot], max(act_min[slot], value))
            decay = math.exp(-timestep / tau[slot]) if tau[slot] else 0
            memory[load] = scale * decay * start[slot]
            weight[load] = scale * (1 - decay)
            break
    identity = np.eye(nu)
    zero = np.zeros_like(identity)
    cross = np.zeros((nu, nv))
    system = np.block([
        [identity, -timestep * identity, zero, cross],
        [zero, identity, zero, -actuator_moment],
        [np.diag(weight * kp), np.diag(weight * kd), identity, cross],
        [cross.T, cross.T, -timestep * actuator_moment.T, inertia],
    ])
    rhs = np.concatenate([actuator_length, actuator_velocity,
                          memory + weight * (kp * target_length + kd * target_velocity), timestep * qfrc_applied])
    raw = np.linalg.solve(system, rhs)[2 * nu:3 * nu]
    final = act.copy()
    force = np.zeros(nu)
    for load, drive in np.argwhere(selected):
        slot = load, drive
        scale = gain[slot] * derating[slot]
        change = raw[load] / scale - start[slot]
        change = min(timestep * rate_up[slot], max(-timestep * rate_down[slot], change))
        final[slot] = min(act_max[slot], max(act_min[slot], start[slot] + change))
        force[load] = final[slot] * scale
    load = force @ actuator_moment
    delta = np.linalg.solve(inertia, timestep * (load + qfrc_applied))
    return selected, start, final, raw, force, load, delta


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,nu,nv', [(1, 3, 2), (7, 2, 3), (129, 3, 2)])
def test_dense_mixed_history(dtype, nenv, nu, nv):
    rng = np.random.default_rng(73)
    loads = (nenv, nu)
    drives = (*loads, 2)

    def sample(shape, low=-1, high=1):
        return rng.uniform(low, high, shape).astype(dtype)

    matrix = sample((nenv, nv, nv))
    mode = np.arange(nenv * nu).reshape(loads) % 5
    active = np.stack([mode != 1, mode == 1], axis=-1)
    act = sample(drives)
    gain = sample(drives, 0.5, 2)
    inputs = dict(inertia=matrix @ matrix.swapaxes(1, 2) + 2 * np.eye(nv, dtype=dtype),
                  actuator_moment=sample((nenv, nu, nv)), actuator_length=sample(loads),
                  actuator_velocity=sample(loads), target_length=sample(loads), target_velocity=sample(loads),
                  kp=sample(loads, 1, 4), kd=sample(loads, 0, 2), timestep=sample(nenv, 0.05, 0.25),
                  qfrc_applied=sample((nenv, nv)), act=act, active=active, gain=gain,
                  previous_force=(act * gain * active).sum(axis=-1), tau=sample(drives, 0.1, 0.5),
                  act_min=sample(drives, -2, -1), act_max=sample(drives, 1, 2),
                  rate_down=sample(drives, 1, 10), rate_up=sample(drives, 1, 10))
    inputs['tau'][::3, :, 1] = 0
    for frame in range(4):
        status = (mode + frame) % 5
        inputs['available'] = np.stack([status < 3, status != 4], axis=-1)
        inputs['derating'] = sample(drives, 0.25, 1)
        inputs['derating'][..., 0][status == 2] = 0
        original = {name: value.copy() for name, value in inputs.items()}
        rows = [_dense(**{name: value[index].astype(float) for name, value in inputs.items()})
                for index in range(nenv)]
        result = implicit_pd_transfer.step(**inputs)
        for name, value in inputs.items():
            np.testing.assert_array_equal(value, original[name])
        _reference_check(result, [np.stack(column) for column in zip(*rows, strict=True)], dtype)
        inputs.update(active=result.active, act=result.act, previous_force=result.actuator_force)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    if request.param == 'nki':
        return lambda kernel, args, tag: kernel.simulate_batch(*args)
    from tests.support import compiled as compiled_support

    def compiled(kernel, args, tag):
        folder = tmp_path / tag
        folder.mkdir()
        neff, outputs = compiled_support.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _check(result, expected, previous):
    from neuron_sim.actuation.pd.implicit_pd_transfer import kernel as transfer

    np.testing.assert_array_equal(result.active, expected.active, strict=True)
    idle = ~result.active
    for state in (result.initial_act, result.act):
        np.testing.assert_array_equal(state[idle], previous[idle], strict=True)
    offline = idle.all(axis=-1)
    for force in (result.unlimited_force, result.actuator_force):
        np.testing.assert_array_equal(force[offline], 0)
    for name in transfer.BINDING.writes[1:]:
        actual, reference = getattr(result, name), getattr(expected, name)
        assert actual.dtype == reference.dtype == np.float32 and actual.shape == reference.shape
        error = np.abs(actual.astype(float) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(float))))
        assert ratio.max() <= 1, name


def _trajectory(launch, inputs, changes):
    from neuron_sim.actuation.pd.implicit_pd_transfer import kernel as transfer

    nenv, nu, nv = np.shape(inputs['actuator_moment'])
    kernel = transfer.build(nu=nu, nv=nv)
    history = {}
    results = []
    reference = inputs.copy()
    for frame, change in enumerate(changes):
        inputs.update(change)
        reference.update(change)
        data = transfer.bind(**inputs)
        expected = numpy_ref.step(**reference)
        reference.update(active=expected.active, act=expected.act, previous_force=expected.actuator_force)
        batches = []
        for batch, fresh in enumerate(kernel.batches(data)):
            args = dict(zip(kernel.reads, fresh, strict=True))
            if frame:
                last = history[batch]
                args.update(active=last.active, act=last.act, previous_force=last.actuator_force)
            tiles = transfer.TransferResult(*launch(kernel, tuple(args.values()), f'{frame}-{batch}'))
            assert tiles.active.dtype == np.int32
            assert np.isin(tiles.active, [0, 1]).all()
            history[batch] = tiles
            batches.append(tiles)
        arrays = []
        for name in kernel.writes:
            host = getattr(data, name)
            physical = np.concatenate([getattr(batch, name) for batch in batches])
            assert physical.dtype == (np.int32 if name == 'active' else np.float32)
            arrays.append(physical.reshape(-1, *host.shape[1:])[:nenv].astype(host.dtype, copy=False))
        result = transfer.TransferResult(*arrays)
        _check(result, expected, results[-1].act if frame else data.act)
        results.append(result)
    return results


def _axis(**changes):
    return dict(inertia=np.array([[[4]]], np.float32), actuator_moment=[[[-2]]], actuator_length=0,
                actuator_velocity=0, target_length=2, target_velocity=0, kp=8, kd=2, timestep=.25,
                available=True, active=[True, False], gain=[2, 1], derating=[1, .5], act=[1, -7],
                previous_force=2, tau=[.25, .5], qfrc_applied=2) | changes


@pytest.mark.parametrize('change', [
    dict(active=False, previous_force=0), dict(gain=[0, 1]), dict(derating=[0, .5], act_max=[3, 2]),
    dict(kp=0, kd=0), dict(derating=[.25, 1], rate_up=0), dict(tau=0, target_length=-4, rate_down=1),
    dict(available=[False, True], previous_force=-2, act_min=[-3, -2], target_length=-4),
    dict(tau=2**22, target_length=2**20), dict(tau=1.e-5, kp=0, target_velocity=1),
    dict(active=[False, True], available=[False, True], derating=[1, .25], rate_up=0, rate_down=0),
    dict(gain=0, qfrc_applied=-4), dict(active=False, previous_force=0, act_min=0, act_max=0),
])
def test_axis(launch, change):
    _trajectory(launch, _axis(**change), [{}])


def test_interrupted_transfer(launch):
    results = _trajectory(launch, _axis(tau=0, act_max=[1, 5], rate_down=[1, 2]), [
        {}, dict(available=[False, True], target_length=-3), dict(available=True), dict(available=[False, True]),
    ])
    np.testing.assert_array_equal([step.actuator_force.item() for step in results], [2, 1.75, 1.25, 1])
    np.testing.assert_array_equal(results[1].initial_act, [[[1, 4]]])
    np.testing.assert_array_equal(results[3].initial_act, [[[.625, 2.5]]])
    assert results[0].unlimited_force.item() > 5


def test_recovery(launch):
    lost, held, back = _trajectory(launch, _axis(rate_up=1), [
        dict(available=False), dict(available=True, derating=0), dict(derating=1),
    ])
    for result in (lost, held):
        np.testing.assert_array_equal(result.qfrc_actuator, 0)
        np.testing.assert_array_equal(result.delta_qvel, [[.125]])
    np.testing.assert_array_equal(back.initial_act, [[[0, -7]]])
    np.testing.assert_array_equal(back.actuator_force, [[.5]])


@pytest.mark.parametrize('nenv,nu,nv', [(7, 2, 3), (129, 3, 2)])
def test_mixed(launch, nenv, nu, nv):
    rng = np.random.default_rng(173)
    loads = (nenv, nu)
    drives = (*loads, 2)

    def sample(shape, low=-1, high=1):
        return rng.uniform(low, high, shape).astype(np.float32)

    matrix = sample((nenv, nv, nv))
    mode = np.arange(nenv * nu).reshape(loads) % 5
    active = np.stack([mode != 1, mode == 1], axis=-1)
    act, gain = sample(drives), sample(drives, .5, 2)
    inputs = dict(inertia=matrix @ matrix.swapaxes(1, 2) + 2 * np.eye(nv, dtype=np.float32),
                  actuator_moment=sample((nenv, nu, nv)), actuator_length=sample(loads),
                  actuator_velocity=sample(loads), target_length=sample(loads), target_velocity=sample(loads),
                  kp=sample(loads, 1, 4), kd=sample(loads, 0, 2), timestep=sample(nenv, .05, .25),
                  qfrc_applied=sample((nenv, nv)), act=act, active=active, gain=gain,
                  previous_force=(act * gain * active).sum(axis=-1), tau=sample(drives, .1, .5),
                  act_min=sample(drives, -2, -1), act_max=sample(drives, 1, 2),
                  rate_down=sample(drives, 1, 10), rate_up=sample(drives, 1, 10))
    inputs['tau'][::3, :, 1] = 0
    changes = []
    for frame in range(4):
        status = (mode + frame) % 5
        derating = sample(drives, .25, 1)
        derating[..., 0][status == 2] = 0
        changes.append(dict(available=np.stack([status < 3, status != 4], axis=-1), derating=derating))
    _trajectory(launch, inputs, changes)
