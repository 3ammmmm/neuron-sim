"""The corrected Euler exit is the next sleep decision's input."""

from copy import copy
from dataclasses import replace
from typing import NamedTuple

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import loader
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from tests.support.cases import noslip_step_reference as contact
from tests.solver.sleep import test_sleep_step_reference as sleep
from tests.solver.sleep.test_sleep_step import batch

pytestmark = pytest.mark.parametrize('dtype', [np.float32, np.float64])


class Motion(NamedTuple):
    before: np.ndarray
    after: np.ndarray
    rows: np.ndarray
    slip_before: np.ndarray
    slip_after: np.ndarray
    ratio: float


class Frame(NamedTuple):
    motion: Motion | None
    labels: np.ndarray
    active: np.ndarray
    wake: np.ndarray
    timers: np.ndarray


def _advance(model, enabled, engine, state):
    dtype = engine.dtype
    if dtype == np.float32:
        contact.mjref.round_data_f32(state)
    source, baseline = contact.c_reference(model, state, dtype)
    post_source, corrected = contact.c_reference(enabled, state, dtype)
    data = contact_assemble.run(engine, loader.put_data(model, [source], engine, dtype))
    rows = contact._rows(model, source, data)
    mask = data.efc_active.copy()
    plain = solve_newton.run(engine, data)
    post = noslip_step.run(replace(engine, opt=replace(engine.opt, noslip_iterations=1)), plain)
    tangent = data.efc_J[0, rows[1:]]
    reference = source.efc_J.reshape(-1, model.nv)[1:]
    ratios = []
    velocities = []
    for options, entry, solved, result in ((model, source, baseline, plain), (enabled, post_source, corrected, post)):
        equal(result.efc_active, mask, err_msg='active rows')
        equal(result.qvel[0], state.qvel.astype(dtype))
        assert not result.overflow_count.any()
        contact._check_solve(options, entry, result, rows)
        mujoco.mj_Euler(options, solved)
        advanced = integrate_euler.run(engine, result)
        contact._fields(advanced, solved, 'integrate_euler', ('qpos', 'qvel', 'time', 'qacc_warmstart'))
        velocity = advanced.qvel[0].copy()
        assert velocity.dtype == dtype
        ratios.append(contact._ratio('tangent', tangent @ velocity, reference @ solved.qvel, dtype))
        velocities.append(velocity)
    before, after = velocities
    motion = Motion(before, after, mask, tangent @ before, tangent @ after, max(ratios))
    state.qpos[:] = advanced.qpos[0]
    state.qvel[:] = after
    state.qacc_warmstart[:] = advanced.qacc_warmstart[0]
    state.time = advanced.time[0]
    return corrected.qvel.copy(), motion


def _decision(model, data, motion):
    velocity = data.qvel.copy()
    if motion is not None:
        velocity[0, 0, :3] = motion.after
    return sleep_step.run(model, data.replace(qvel=velocity))


def _history(dtype, speed, pulse=None, linked=False, airborne=False):
    model, state = contact._scene('rest', dtype)
    _, params = sleep._scene(1, dtype)
    control, data = batch(dtype, nbody=6, nedge=5)
    for name in ('dt', 'sleep_duration', 'linear_threshold', 'angular_threshold'):
        setattr(control, name, params[name])
    data.edges[:] = params['edges']
    data.valid[:] = params['valid'] & linked
    data.inv_mass.fill(1)
    groups = ((0, 2, 4), (1, 3, 5)) if linked else tuple((body,) for body in range(6))
    model.opt.timestep = control.dt
    model.opt.gravity[2] = -0.875
    model.geom_solref[:, 0] = 0.5
    model.geom_solimp[:, :2] = 0.875
    model.geom_friction[:, 0] = 2
    state.qpos[-1] = 0.25 if airborne else -0.02734375
    state.qfrc_applied[:] = 0
    state.qvel[0] = speed
    engine = loader.put_model(model).cast(dtype)
    enabled = copy(model)
    enabled.opt.noslip_iterations = 1
    timers = np.zeros(6, dtype)
    expected = np.zeros((6, 3))
    history = []
    for index in range(2 if airborne else 14):
        asleep = timers == control.sleep_duration
        motion = None
        if not asleep[0]:
            expected[0], motion = _advance(model, enabled, engine, state)
        target = pulse if index == 7 else None
        if target is not None:
            assert asleep[target]
            data.xfrc_applied[0, target, 0] = 1.5 if target == 0 else 0.25
        data = _decision(control, data, motion)
        labels = np.empty(6, np.int32)
        wake = np.zeros(6, bool)
        for label, group in enumerate(groups):
            members = list(group)
            labels[members] = label
            wake[members] = target in group
            speeds = [np.linalg.norm(expected[body]) for body in group]
            if dtype == np.float32:
                band = 16 * np.finfo(dtype).eps * (1 + control.linear_threshold)
                assert all(abs(value - control.linear_threshold) > band for value in speeds)
            elapsed = min(timers[members]) + control.dt
            if target in group or max(speeds) > control.linear_threshold:
                elapsed = 0
            timers[members] = min(control.sleep_duration, elapsed)
        active = timers < control.sleep_duration
        equal(data.flags, 0)
        equal(data.body_island[0], labels)
        equal(data.nisland, len(groups))
        equal(data.wake[0], wake)
        equal(data.quiet_time[0], timers, strict=True, err_msg='quiet_time')
        equal(data.active[0], active)
        equal(data.sleeping[0], ~active)
        equal(data.first_awake[0], asleep & active)
        equal(data.xfrc_applied, 0)
        expected[~active] = 0
        if target is not None:
            expected[target, 0] = control.dt * (1.5 if target == 0 else 0.25)
        equal(data.qvel[0, ~active], 0)
        equal(data.qvel[0, 1:, :3], expected[1:])
        if motion is not None and active[0]:
            equal(data.qvel[0, 0, :3], motion.after)
        else:
            equal(data.qvel[0, 0, :3], expected[0])
        if not active[0] or asleep[0]:
            state.qvel[:] = data.qvel[0, 0, :3]
            state.qacc_warmstart[:] = 0
            if active[0]:
                state.qpos[:] += control.dt * state.qvel
        history.append(Frame(motion, data.body_island.copy(), data.active.copy(), data.wake.copy(),
                             data.quiet_time.copy()))
    return history


@pytest.mark.parametrize('speed', [0., 0.14, 7 / 48 - 1 / 8192, 7 / 48 + 1 / 8192, -0.32])
def test_corrected_history(dtype, speed, record_property):
    frames = _history(dtype, speed)
    first = frames[0].motion
    assert first.rows.sum() == 3
    limit = sleep._scene(1, dtype)[1]['linear_threshold']
    if speed == 0.14:
        assert np.linalg.norm(first.slip_after) < limit < np.linalg.norm(first.slip_before)
    if abs(speed - 7 / 48) < 1 / 4096:
        assert (np.linalg.norm(first.slip_after) > limit) == (speed > 7 / 48)
    assert all(not frame.active.any() for frame in frames[-3:])
    record_property('max_ratio', max(frame.motion.ratio for frame in frames if frame.motion))
    record_property('threshold_points', 0)


@pytest.mark.parametrize(('pulse', 'linked'), [(0, False), (0, True), (2, True)])
def test_sleep_then_force(dtype, pulse, linked):
    frames = _history(dtype, -0.32, pulse, linked)
    assert not frames[6].active.any()
    assert frames[7].wake.sum() == (3 if linked else 1)
    assert frames[7].wake[0, 0] and not frames[8].wake.any()
    assert frames[8].motion.rows.sum() == 3
    assert not frames[-1].active.any()


def test_empty_rows(dtype):
    for frame in _history(dtype, 0.14, airborne=True):
        assert not frame.motion.rows.any()
        equal(frame.motion.before, frame.motion.after)
        assert frame.active[0, 0]


@pytest.mark.parametrize('fault', ['uncorrected', 'early_clear', 'twice'])
def test_reject_wrong_order(dtype, fault, monkeypatch):
    original = _decision
    correct = noslip_step.run

    def wrong_decision(model, data, motion):
        if fault == 'uncorrected':
            motion = motion._replace(after=motion.before)
        result = original(model, data, motion)
        return original(model, result, motion) if fault == 'twice' else result

    def early_clear(model, data):
        return correct(model, data.replace(efc_active=np.zeros_like(data.efc_active)))

    if fault == 'early_clear':
        monkeypatch.setattr(noslip_step, 'run', early_clear)
    else:
        monkeypatch.setitem(globals(), '_decision', wrong_decision)
    with pytest.raises(AssertionError, match='active rows' if fault == 'early_clear' else 'quiet_time'):
        _history(dtype, 0.14)
