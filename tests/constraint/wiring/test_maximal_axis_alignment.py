"""Joint('axis') in the maximal joint sweep against maximal_axis_alignment on the same state.

The operator takes body-frame inverse inertias; the sweep hands it the free motion's world-frame
inverse inertias carried back into each body's frame.
"""

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_axis_alignment import reference as maximal_axis_alignment
from neuron_sim.primitives.vector_math import reference as _math
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, check, local


def test_axis_alignment_joint():
    axes = ((0, 0, 1), (0, 0, 1))
    compliance = 1e-3

    def project(before, free, valid):
        rotation = _math.quat_to_mat(before['xquat'])
        body = rotation.swapaxes(-1, -2) @ free.inv_inertia @ rotation
        result = maximal_axis_alignment.run(before['xpos'], before['xquat'], local(before, axes, 2, 3),
                                            free.velocity, free.omega, body, BETA, DT, compliance, valid)
        return result.velocity, result.omega, result.impulse, result.no_response

    joint = ns.constraint.Joint('axis', (0, 1), ANCHORS, axes, params={'compliance': compliance})
    check(joint, project)
