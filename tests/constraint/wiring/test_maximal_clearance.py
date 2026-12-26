"""Joint('clearance') in the maximal joint sweep against maximal_clearance on the same state."""

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_clearance import reference as maximal_clearance
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, check, local


def test_clearance_joint():
    limits = (0., .001)

    def project(before, free, valid):
        result = maximal_clearance.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3), free.velocity,
                                       free.omega, free.inv_inertia, free.inv_mass, limits, DT, valid=valid)
        return result.velocity, result.omega, result.impulse[:, None], result.no_response

    check(ns.constraint.Joint('clearance', (0, 1), ANCHORS, params={'limits': limits}), project)
