"""cloth_mixed_seam_damage as the stitch force of the cloth step: Options(stitch='mixed')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case
from tests.cloth.wiring.test_cloth_seam_rotation import frames

PARAMETERS = dict(stiffness=(3., 2., 1.5), onset=(.5, .25, .5), failure=np.array([3., 2., 4.], np.float32))


def test_cloth_mixed_seam_damage_stitches():
    model, snapshot = case.seamed()
    _, before, after = case.stepped(model, snapshot, stitch='mixed',
                                    parameters={'cloth_mixed_seam_damage': PARAMETERS})
    for row in range(snapshot.nenv):
        order = before['seam_id'][row]
        expected = ops.reference('cloth_mixed_seam_damage')(
            before['position'][row:row + 1], frames(before, row), 0., PARAMETERS['stiffness'], PARAMETERS['onset'],
            PARAMETERS['failure'][order], damage=before['seam_damage'][row], active=before['seam_active'][row])
        assert expected.node_force.any()
        assert_array_equal(after['seam_damage'][row], expected.damage[0])
        assert_array_equal(after['seam_active'][row], before['seam_active'][row] & ~expected.failed[0])
        assert_array_equal(after['point_force'][row], expected.force[0])
        assert_array_equal(after['external_force'][row], expected.node_force[0])
    case.check_motion(before, after)
