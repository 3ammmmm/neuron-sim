"""Sweep(method='wake') in the maximal step against maximal_wake_solve on the same state, history carried."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_mixed_joint_step import reference as maximal_mixed_joint_step
from neuron_sim.constraint.maximal.maximal_wake_solve import reference as maximal_wake_solve
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, STATE
from tests.constraint.wiring.test_maximal_mixed_joint_step import AXES, RESULT, check_anchors, swept

SLEEP = {'linear_threshold': .01, 'angular_threshold': .01, 'sleep_duration': .5}
CARRIED = ('qacc_warmstart', 'sleeping', 'quiet_time', 'prev_xpos', 'prev_xquat', 'wake', 'wake_history_key',
           'wake_history_valid', 'wake_history_impulse')
JOINTS = (ns.constraint.Joint('hinge', (0, 1), ANCHORS, AXES, params={'target_speed': .5, 'max_force': 2.}),)


def expected(before):
    """maximal_wake_solve on the state read before a step; a zero previous pose stands for the current one."""
    previous = np.any(before['prev_xquat'] != 0, axis=-1)[..., None]
    body = sleep_commit.SleepState(before['xpos'], before['xquat'],
                                   np.concatenate((before['velocity'], before['omega']), axis=-1),
                                   before['qacc_warmstart'], before['sleeping'])
    history = maximal_wake_solve.History(before['wake_history_key'].astype(np.int64), before['wake_history_valid'],
                                         before['wake_history_impulse'])
    joint = maximal_mixed_joint_step.Joint('hinge', (0, 1), ANCHORS, before['active'][:, 0], AXES,
                                           target_speed=.5, max_force=2.)
    return maximal_wake_solve.run(
        body, before['quiet_time'], np.where(previous, before['prev_xpos'], before['xpos']),
        np.where(previous, before['prev_xquat'], before['xquat']), before['mass'], before['inertia'],
        before['force'], before['torque'], before['gravity'], DT, (joint,), np.arange(1), before['beta'], 2,
        **SLEEP, fixed=before['fixed'], kinematic=before['kinematic'], history=history)


def stepped(sim):
    solver = sim.solver('rigid')
    before = solver.read(*STATE, 'beta', *CARRIED)
    result = expected(before)
    sim.step()
    after = solver.read(*RESULT, *CARRIED)
    assert_array_equal(after['xpos'], result.state.xpos)
    assert_array_equal(after['xquat'], result.state.xquat)
    assert_array_equal(after['velocity'], result.state.qvel[..., :3])
    assert_array_equal(after['omega'], result.state.qvel[..., 3:])
    assert_array_equal(after['impulse'][..., :5], result.impulse[..., :5])
    assert_array_equal(after['impulse'][..., 5], result.impulse[..., 5] - result.impulse[..., 6])
    assert_array_equal(after['no_response'], result.no_response)
    assert_array_equal(after['qacc_warmstart'], result.state.qacc_warmstart)
    assert_array_equal(after['sleeping'], result.state.sleeping)
    assert_array_equal(after['quiet_time'], result.quiet_time)
    assert_array_equal(after['prev_xpos'], before['xpos'])
    assert_array_equal(after['prev_xquat'], before['xquat'])
    assert_array_equal(after['wake'], result.wake)
    assert_array_equal(after['wake_history_key'], result.history.key.astype(np.uint64))
    assert_array_equal(after['wake_history_valid'], result.history.valid)
    assert_array_equal(after['wake_history_impulse'], result.history.impulse)
    check_anchors(before, after)
    return before, after


def test_wake_sweep_carries_sleep_state_and_history():
    sweep = ns.constraint.Sweep(JOINTS, method='wake', iterations=2, sleep=SLEEP)
    sim = swept(sweep, kinematic=np.array([True, False]))
    before, after = stepped(sim)
    assert not before['prev_xquat'].any() and not before['wake_history_valid'].any()
    assert after['wake_history_valid'].any()
    stepped(sim)


def test_wake_sweep_needs_its_thresholds():
    with pytest.raises(ValueError, match='sleep thresholds'):
        swept(ns.constraint.Sweep(JOINTS, method='wake'))
    with pytest.raises(ValueError, match='warmstart'):
        swept(ns.constraint.Sweep(JOINTS, method='wake', sleep=SLEEP, warmstart=True))
