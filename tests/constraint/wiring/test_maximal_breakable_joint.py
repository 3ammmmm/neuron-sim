"""Sweep(method='breakable') in the maximal step against maximal_breakable_joint, failure clocks carried."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_breakable_joint import reference as maximal_breakable_joint
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, STATE, local
from tests.constraint.wiring.test_maximal_mixed_joint_step import RESULT, check_anchors, swept

LIMITS = (0., 0.)
HOLD = (1.5 * DT, 1.5 * DT)
CLOCKS = ('break_step', 'break_time', 'break_warm', 'break_duration', 'break_first_step', 'break_first_time',
          'break_first_load', 'break_cause', 'just_broken')
JOINTS = (ns.constraint.Joint('fixed', (0, 1), ANCHORS, params={'limits': LIMITS, 'hold': HOLD}),)


def stepped(sim):
    """Step once; compare with maximal_breakable_joint on the state before (step counter as a column)."""
    solver = sim.solver('rigid')
    before = solver.read(*STATE, 'beta', *CLOCKS)
    clocks = maximal_breakable_joint.BreakState(
        before['break_step'].astype(np.int64)[:, None], before['break_time'], before['break_warm'],
        before['break_duration'], before['break_first_step'].astype(np.int64), before['break_first_time'],
        before['break_first_load'], before['break_cause'])
    result = maximal_breakable_joint.run(
        before['xpos'], before['xquat'], before['velocity'], before['omega'], before['mass'], before['inertia'],
        before['force'], before['torque'], before['gravity'], DT, ((0, 1),), local(before, ANCHORS, 2, 3)[:, None],
        local(before, ((1, 0, 0, 0), (1, 0, 0, 0)), 2, 4)[:, None], local(before, (0, 0, 0), 3)[:, None],
        local(before, (1, 0, 0, 0), 4)[:, None], LIMITS, HOLD, state=clocks, beta=before['beta'][:, None],
        valid=before['active'], iterations=2, fixed=before['fixed'], kinematic=before['kinematic'])
    sim.step()
    after = solver.read(*RESULT, *CLOCKS)
    for name in ('xpos', 'xquat', 'velocity', 'omega', 'impulse'):
        assert_array_equal(after[name], getattr(result, name), err_msg=name)
    assert_array_equal(after['no_response'], ~result.active)
    state = result.state
    assert_array_equal(after['break_step'], state.step[:, 0])
    assert_array_equal(after['break_time'], state.time)
    assert_array_equal(after['break_warm'], state.warm)
    assert_array_equal(after['break_duration'], state.duration)
    assert_array_equal(after['break_first_step'], state.first_step)
    assert_array_equal(after['break_first_time'], state.first_time)
    assert_array_equal(after['break_first_load'], state.first_load)
    assert_array_equal(after['break_cause'], state.cause)
    assert_array_equal(after['just_broken'], result.just_broken)
    check_anchors(before, after)
    return before, after


def test_breakable_sweep_breaks_after_hold():
    sim = swept(ns.constraint.Sweep(JOINTS, method='breakable', iterations=2))
    before, after = stepped(sim)
    assert (before['break_first_step'] == -1).all() and (before['break_first_time'] == -1).all()
    assert not after['just_broken'].any()
    _, after = stepped(sim)
    assert after['just_broken'].all() and (after['break_first_step'] == 1).all()
    _, after = stepped(sim)
    assert after['no_response'].all() and not after['just_broken'].any()


def test_breakable_sweep_takes_fixed_joints_with_limits_and_hold():
    with pytest.raises(ValueError, match='maximal_breakable_joint'):
        swept(ns.constraint.Sweep((ns.constraint.Joint('ball', (0, 1), ANCHORS),), method='breakable'))
    with pytest.raises(ValueError, match='hold'):
        swept(ns.constraint.Sweep((ns.constraint.Joint('fixed', (0, 1), ANCHORS, params={'limits': LIMITS}),),
                                  method='breakable'))
