"""Sweep(method='iterated') in the maximal step against maximal_mixed_joint_step on the same state.

The helpers here attach a two-body population swept by a ``Sweep`` record and check the anchors the
other sweep methods report; the wake and breakable sweep tests import them.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_mixed_joint_step import reference as maximal_mixed_joint_step
from neuron_sim.primitives.vector_math import reference as _math
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, STATE, XML, local, population

AXES = ((0, 0, 1), (0, 0, 1))
LIMITS = (-.05, .05)
SPEED = .5
FORCE = 2.
RESULT = ('xpos', 'xquat', 'velocity', 'omega', 'anchors', 'anchor_velocity', 'impulse', 'no_response')


def swept(sweep, nenv=3, **masks):
    """A Sim whose rigid topic carries the two-body population swept by ``sweep``; ``masks`` as MaximalBodies."""
    sim = ns.Sim(XML, nenv, 'reference')
    sim.attach(ns.rigid.Options(maximal=ns.rigid.MaximalBodies(**population(nenv), joints=sweep, beta=BETA,
                                                               **masks)))
    return sim


def check_anchors(before, after, index=0, ends=(0, 1)):
    """Anchors and anchor velocities of joint ``index`` at the step's input pose and speeds."""
    ends = list(ends)
    arms = _math.rotate(local(before, ANCHORS, 2, 3), before['xquat'][:, ends])
    assert_array_equal(after['anchors'][:, index], before['xpos'][:, ends] + arms)
    assert_array_equal(after['anchor_velocity'][:, index],
                       before['velocity'][:, ends] + np.cross(before['omega'][:, ends], arms))


def test_iterated_sweep_with_stops_and_motor():
    joint = ns.constraint.Joint('hinge', (0, 1), ANCHORS, AXES,
                                params={'limits': LIMITS, 'target_speed': SPEED, 'max_force': FORCE})
    sim = swept(ns.constraint.Sweep((joint,), method='iterated', iterations=3))
    solver = sim.solver('rigid')
    before = solver.read(*STATE, 'beta')
    record = maximal_mixed_joint_step.Joint('hinge', (0, 1), ANCHORS, before['active'][:, 0], AXES, (1, 0, 0, 0),
                                            LIMITS, 0, SPEED, FORCE)
    expected = maximal_mixed_joint_step.run(
        before['xpos'], before['xquat'], before['velocity'], before['omega'], before['mass'], before['inertia'],
        before['force'], before['torque'], before['gravity'], DT, (record,), before['beta'], 3,
        before['fixed'], before['kinematic'])
    sim.step()
    after = solver.read(*RESULT)
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        assert_array_equal(after[name], getattr(expected, name), err_msg=name)
    assert_array_equal(after['impulse'][:, 0, 0], expected.motor_impulse[:, -1, 0])
    assert_array_equal(after['impulse'][:, 0, 1:3], expected.limit_impulse[:, -1, 0])
    assert not after['impulse'][:, 0, 3:].any()
    assert_array_equal(after['no_response'], expected.no_response[:, -1])
    check_anchors(before, after)


def test_iterated_sweep_refuses_other_kinds():
    with pytest.raises(ValueError, match='maximal_mixed_joint_step'):
        swept(ns.constraint.Sweep((ns.constraint.Joint('point_line', (0, 1), ANCHORS),), method='iterated'))
