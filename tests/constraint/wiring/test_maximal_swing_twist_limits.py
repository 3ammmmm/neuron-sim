"""Joint('ball', params={'cone': ...}) against the ball projection and then maximal_swing_twist_limits."""

import numpy as np

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_ball_joint import reference as maximal_ball_joint
from neuron_sim.constraint.maximal.maximal_swing_twist_limits import reference as maximal_swing_twist_limits
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, check, local

CONE = .05
# a twist pinned at zero: one twist row is active in every environment
TWIST = (0., 0.)


def test_swing_twist_limits():
    def project(before, free, valid):
        ball = maximal_ball_joint.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3), free.velocity,
                                      free.omega, free.inv_inertia, free.inv_mass, BETA, DT, valid)
        limit = maximal_swing_twist_limits.solve(before['xquat'], local(before, (1, 0, 0, 0), 2, 4), ball.omega,
                                                 free.inv_inertia, CONE, TWIST, BETA, DT, valid)
        assert limit.active[:, 1:].any(axis=1).all()
        return ball.velocity, limit.omega, np.concatenate((ball.impulse, limit.impulse), axis=1), ball.no_response

    check(ns.constraint.Joint('ball', (0, 1), ANCHORS, params={'cone': CONE, 'limits': TWIST}), project)
