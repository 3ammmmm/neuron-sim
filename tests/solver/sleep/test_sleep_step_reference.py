"""Closed-form sleep histories and free trajectories, indexed by body ID."""

import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from tests.support.cases.sleep_step_reference import sleep_step

DT = 1 / 8
DURATION = 7 / 16
LABELS = np.array([0, 1, 0, 1, 0, 1], np.int32)
pytestmark = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def _scene(nenv, dtype):
    shape = (nenv, 6)
    xpos = np.arange(nenv * 18, dtype=dtype).reshape(*shape, 3) / 16
    xquat = np.zeros((*shape, 4), dtype)
    xquat[..., 0] = 1
    qvel = np.zeros((*shape, 6), dtype)
    state = SleepState(xpos, xquat, qvel, qvel.copy(), np.zeros(shape, bool))
    edges = np.broadcast_to(np.array([[4, 2], [3, 5], [0, 4], [1, 3], [2, 5]], np.int32), (nenv, 5, 2))
    valid = np.ones((nenv, 5), bool)
    valid[:, -1] = False
    params = dict(edges=edges, valid=valid, inv_mass=np.full(shape, 0.5, dtype),
                  inv_inertia=np.broadcast_to(np.eye(3, dtype=dtype) / 4, (*shape, 3, 3)),
                  dt=DT, sleep_duration=DURATION, linear_threshold=1 / 16, angular_threshold=1 / 8)
    return state, params


def _check(frame, labels, timers, source, wake, first, xpos, qvel, warmstart, seed, xquat):
    shape = timers.shape
    expected = dict(body_island=np.broadcast_to(labels, shape), quiet_time=timers,
                    active=timers < DURATION, source=source, wake=wake, first_awake=first,
                    flags=np.zeros(shape[0], np.int32), seed=seed)
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(frame, name), value, strict=True, err_msg=name)
    state = frame.state
    for name, value in dict(sleeping=timers == DURATION, xpos=xpos, qvel=qvel,
                            qacc_warmstart=warmstart).items():
        np.testing.assert_array_equal(getattr(state, name), value, strict=True, err_msg=name)
    assert state.xquat.dtype == xpos.dtype
    frozen = ~np.any(qvel[..., 3:], axis=-1)
    np.testing.assert_array_equal(state.xquat[frozen], xquat[frozen])
    error = np.abs(state.xquat.astype(np.float64) - xquat)
    bound = 16 * np.finfo(xpos.dtype).eps * (np.abs(xquat) + 1)
    assert np.max(error / bound) <= 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_staggered_sleep_and_resume(dtype, nenv):
    state, params = _scene(nenv, dtype)
    rows = np.arange(nenv)
    group = np.broadcast_to(LABELS, state.sleeping.shape)
    start = ((rows[:, None] + group) % 3).astype(dtype) * DT
    timers = start.copy()
    timers[:, 2:4] += DT
    origin = state.xpos.copy()
    identity = state.xquat.astype(np.float64)
    zero = np.zeros_like(state.qvel)
    none = np.zeros_like(state.sleeping)
    target = rows % 3
    source = (np.arange(6) == np.where(target == 0, 0, 5)[:, None]) & (target[:, None] != 2)
    affected = group == target[:, None]
    pulse = zero.copy()
    pulse[source] = [8, -4, 2, 0, 0, 16]
    acceleration = zero.copy()
    acceleration[source] = [4, -2, 1, 0, 0, 4]
    for step in range(1, 9):
        if step == 6:
            state = state._replace(qvel=np.full_like(zero, 3), qacc_warmstart=np.full_like(zero, -7))
        frame = sleep_step(state, timers, xfrc_applied=pulse if step == 6 else zero, **params)
        expected = np.minimum(start + step * DT, DURATION)
        elapsed = max(0, step - 5)
        if elapsed:
            expected[affected] = 0
        velocity = DT * acceleration if elapsed else zero
        position = origin + elapsed * DT * velocity[..., :3]
        quat = identity.copy()
        half_angle = elapsed * DT**2 * 4 / 2
        quat[source, 0] = np.cos(half_angle)
        quat[source, 3] = np.sin(half_angle)
        wake = affected if step == 6 else none
        _check(frame, group, expected, source if step == 6 else none, wake, wake, position, velocity,
               acceleration if step == 6 else zero, acceleration if step == 7 else zero, quat)
        state, timers = frame.state, frame.quiet_time


def test_split_rejoin_during_motion(dtype):
    state, params = _scene(2, dtype)
    state.sleeping[:] = True
    timers = np.full(state.sleeping.shape, DURATION, dtype)
    origin, identity = state.xpos.copy(), state.xquat.copy()
    zero = np.zeros_like(state.qvel)
    none = np.zeros_like(state.sleeping)
    source = none.copy()
    source[:, 2] = True
    pulse = zero.copy()
    pulse[source, 1] = 8
    acceleration = zero.copy()
    acceleration[source, 1] = 4
    velocity = acceleration * DT
    split = np.array([[0, 1, 1, 1, 0, 1], LABELS], np.int32)
    hit = np.array([[False, True, True, True, False, True], [True, False, True, False, True, False]])
    for step in range(1, 7):
        params['valid'][0, [0, 4]] = [step != 1, step == 1]
        frame = sleep_step(state, timers, xfrc_applied=pulse if step == 1 else zero, **params)
        expected = np.zeros_like(timers)
        expected[1, 1::2] = DURATION
        wake, first = none.copy(), none.copy()
        if step == 1:
            expected[~hit] = DURATION
            wake = first = hit
        else:
            expected[0, 1::2] = min((step - 1) * DT, DURATION)
            if step == 2:
                wake[0, ::2] = True
                first[0, [0, 4]] = True
        seed = zero.copy()
        if step == 2:
            seed[1] = acceleration[1]
        _check(frame, split if step == 1 else LABELS, expected, source if step == 1 else none,
               wake, first, origin + step * DT * velocity[..., :3], velocity,
               acceleration if step == 1 else zero, seed, identity)
        state, timers = frame.state, frame.quiet_time


def test_sleep_stops_slow_drift(dtype):
    state, params = _scene(1, dtype)
    origin, identity = state.xpos.copy(), state.xquat.copy()
    timers = np.zeros_like(state.sleeping, dtype=dtype)
    drift = state.qvel.copy()
    drift[0, 4, 0] = 1 / 32
    state = state._replace(qvel=drift.copy())
    zero = np.zeros_like(drift)
    none = np.zeros_like(state.sleeping)
    for step in range(1, 6):
        frame = sleep_step(state, timers, xfrc_applied=zero, **params)
        expected = np.full_like(timers, min(step * DT, DURATION))
        _check(frame, LABELS, expected, none, none, none, origin + min(step, 3) * DT * drift[..., :3],
               drift if step < 4 else zero, zero, zero, identity)
        state, timers = frame.state, frame.quiet_time


def test_merge_clocks_then_detach_and_spin(dtype):
    state, params = _scene(1, dtype)
    origin, identity = state.xpos.copy(), state.xquat.astype(np.float64)
    timers = np.where(LABELS[None] == 0, 2 * DT, 0).astype(dtype)
    zero = np.zeros_like(state.qvel)
    none = np.zeros_like(state.sleeping)
    source = none.copy()
    source[0, 5] = True
    pulse = zero.copy()
    pulse[source, 5] = -16
    acceleration = pulse / 4
    for step in range(1, 7):
        params['valid'][:] = step <= 4
        frame = sleep_step(state, timers, xfrc_applied=pulse if step == 5 else zero, **params)
        labels = np.zeros(6, np.int32) if step <= 4 else np.arange(6, dtype=np.int32)
        expected = np.full_like(timers, min(step * DT, DURATION))
        quat = identity.copy()
        if step > 4:
            expected[source] = 0
            half_angle = -2 * DT**2 * (step - 4)
            quat[source, 0] = np.cos(half_angle)
            quat[source, 3] = np.sin(half_angle)
        wake = source if step == 5 else none
        _check(frame, labels, expected, wake, wake, wake, origin, acceleration * DT if step > 4 else zero,
               acceleration if step == 5 else zero, acceleration if step == 6 else zero, quat)
        state, timers = frame.state, frame.quiet_time
