"""cloth_sliding_seam as the stitch force of the cloth step: Options(stitch='sliding')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(rails=(np.array([0, 2]), np.array([1, 3])), knots=(np.array([0., 1.]), np.array([0., 1.])),
                  coordinate=np.array([[.5, .5]]), limits=(-.4, .4), stiffness=2., tangent_stiffness=3.,
                  friction=.1)


def test_cloth_sliding_seam_stitches():
    model, snapshot = case.panel()
    _, before, after = case.stepped(model, snapshot, stitch='sliding', parameters={'cloth_sliding_seam': PARAMETERS},
                                    fields={'cloth_slip': .125})
    values = dict(PARAMETERS)
    rails = values.pop('rails')
    for row in range(snapshot.nenv):
        expected = ops.reference('cloth_sliding_seam')(
            before['position'][row:row + 1], before['velocity'][row:row + 1],
            tuple(case.slot_of(before, row, rail) for rail in rails), **values,
            slip=before['cloth_slip'][row:row + 1], fixed=before['fixed'][row:row + 1])
        assert expected.node_force.any()
        assert_array_equal(after['cloth_slip'][row], expected.slip[0])
        assert_array_equal(after['external_force'][row], expected.node_force[0])
    assert_array_equal(before['cloth_slip'], .125)
    assert not after['point_force'].any()
    assert_array_equal(after['seam_damage'], before['seam_damage'])
    case.check_motion(before, after)
