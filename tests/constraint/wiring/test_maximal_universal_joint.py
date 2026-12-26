"""Joint('universal') in the maximal joint sweep against maximal_universal_joint on the same state."""

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_universal_joint import reference as maximal_universal_joint
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, check, local


def test_universal_joint():
    axes = ((1, 0, 0), (0, 1, 0))

    def project(before, free, valid):
        result = maximal_universal_joint.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                             local(before, axes, 2, 3), free.velocity, free.omega,
                                             free.inv_inertia, free.inv_mass, BETA, DT, valid)
        return result.velocity, result.omega, result.impulse, result.no_response

    check(ns.constraint.Joint('universal', (0, 1), ANCHORS, axes), project)
