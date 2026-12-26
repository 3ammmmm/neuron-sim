"""Joint('point_plane') in the maximal joint sweep against max_point_plane on the same state."""

import neuron_sim as ns
from neuron_sim.constraint.maximal.max_point_plane import reference as max_point_plane
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, check, local


def test_point_plane_joint():
    normal = (0, 0, 1)

    def project(before, free, valid):
        result = max_point_plane.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3), free.velocity,
                                     free.omega, free.inv_inertia, free.inv_mass, local(before, normal, 3),
                                     BETA, DT, valid)
        return result.velocity, result.omega, result.impulse[:, None], result.no_response

    check(ns.constraint.Joint('point_plane', (0, 1), ANCHORS, params={'local_normal': normal}), project)
