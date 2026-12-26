"""Joint('planar') in the maximal joint sweep against maximal_planar on the same state."""

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_planar import reference as maximal_planar
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, check, local


def test_planar_joint():
    frame = (((1, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, 1, 0)))

    def project(before, free, valid):
        result = maximal_planar.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                    local(before, frame, 2, 2, 3), free.velocity, free.omega, free.inv_inertia,
                                    free.inv_mass, BETA, DT, valid)
        return result.velocity, result.omega, result.impulse, result.no_response

    check(ns.constraint.Joint('planar', (0, 1), ANCHORS, params={'local_frame': frame}), project)
