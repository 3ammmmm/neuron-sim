"""cloth_mixed_seam_damage as the stitch force of the cloth step: Options(stitch='mixed')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case
from tests.cloth.wiring.test_cloth_seam_rotation import frames

# The stitched edges of the shuffled strip start about one unit apart with folds of up to 2.55 rad, so the onset
# scales are of that size: each row then has one stitch that fails on this step and one that is damaged but still
# carries force. Onsets of a quarter unit failed every live stitch at once and left no force to compare.
PARAMETERS = dict(stiffness=(3., 2., 1.5), onset=(1., .5, 1.), failure=np.array([3., 2., 4.], np.float32))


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
        assert expected.failed[0].any() and (expected.valid[0] & ~expected.failed[0]).any()
        assert_array_equal(after['seam_damage'][row], expected.damage[0])
        assert_array_equal(after['seam_active'][row], before['seam_active'][row] & ~expected.failed[0])
        assert_array_equal(after['point_force'][row], expected.force[0])
        assert_array_equal(after['external_force'][row], expected.node_force[0])
    case.check_motion(before, after)
