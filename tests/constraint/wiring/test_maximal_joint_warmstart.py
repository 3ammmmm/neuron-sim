"""Sweep(warmstart=True): a cold first step, then the saved joint impulses replayed before the next sweep."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_joint_step import reference as maximal_joint_step
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, STATE, XML
from tests.constraint.wiring.test_maximal_gear_joint import three_bodies

AXES = ((0, 0, 1), (0, 0, 1))
HISTORY = ('history_valid', 'history_frame', 'history_active', 'history_impulse')
RESULT = ('xpos', 'xquat', 'velocity', 'omega', 'anchors', 'anchor_velocity', 'impulse', 'no_response')
JOINTS = (ns.constraint.Joint('hinge', (0, 1), ANCHORS, AXES), ns.constraint.Joint('ball', (1, 2), ANCHORS))


def population(joints, nenv):
    sim = ns.Sim(XML, nenv, 'reference')
    sim.attach(ns.rigid.Options(maximal=ns.rigid.MaximalBodies(**three_bodies(nenv), joints=joints, beta=BETA)))
    return sim


def test_warm_start_replays_the_saved_impulses():
    nenv = 3
    warm = population(ns.constraint.Sweep(JOINTS, warmstart=True), nenv)
    cold = population(JOINTS, nenv)
    solver = warm.solver('rigid')
    warm.step()
    cold.step()
    first = solver.read(*RESULT, *HISTORY)
    expected = cold.solver('rigid').read(*RESULT)
    for name in RESULT:
        assert_array_equal(first[name], expected[name])
    assert first['history_valid'].all()
    # the ball joint keeps world axes and its linear impulse
    assert_array_equal(first['history_frame'][:, 1], np.broadcast_to(np.eye(3, dtype=np.float32), (nenv, 3, 3)))
    assert_array_equal(first['history_impulse'][:, 1, :3], first['impulse'][:, 1, :3])
    assert not first['history_impulse'][:, 1, 3:].any()
    assert_array_equal(first['history_active'][:, 0], np.broadcast_to([1, 1, 1, 1, 1, 0], (nenv, 6)))

    before = solver.read(*STATE, 'beta', *HISTORY)
    inputs = {name: before[name] for name in STATE + ('beta',)}
    result, carried = maximal_joint_step.advance(**inputs, dt=DT, joints=JOINTS, warmstart=True,
                                                 state={name: before[name] for name in HISTORY})
    warm.step()
    second = solver.read(*RESULT, *HISTORY)
    for name, value in zip(RESULT, result, strict=True):
        assert_array_equal(second[name], value)
    for name in HISTORY:
        assert_array_equal(second[name], carried[name])


def test_warm_start_refuses_other_kinds():
    with pytest.raises(NotImplementedError, match='maximal_joint_warmstart'):
        population(ns.constraint.Sweep((ns.constraint.Joint('point_line', (0, 1), ANCHORS),), warmstart=True), 3)
