"""Joint('universal', params={'limits': ...}) in the maximal joint sweep against max_universal_limits."""

import numpy as np

import neuron_sim as ns
from neuron_sim.constraint.maximal.max_universal_limits import reference as max_universal_limits
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, check, local

# both angles pinned at zero: one side of each axis is active in every environment
LIMITS = ((0., 0.), (0., 0.))
AXES = ((1, 0, 0), (0, 1, 0))


def test_universal_limits():
    def project(before, free, valid):
        result = max_universal_limits.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                          local(before, AXES, 2, 3), free.velocity, free.omega, free.inv_inertia,
                                          free.inv_mass, LIMITS, 0, BETA, DT, valid, iterations=4)
        assert result.active.any(axis=-1).all()
        rows = np.concatenate((result.joint_impulse, result.impulse[..., 0] - result.impulse[..., 1]), axis=1)
        return result.velocity, result.omega, rows, result.no_response

    check(ns.constraint.Joint('universal', (0, 1), ANCHORS, AXES, params={'limits': LIMITS, 'iterations': 4}),
          project)
