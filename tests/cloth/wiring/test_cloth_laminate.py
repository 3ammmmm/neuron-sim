"""cloth_laminate as the membrane and bending of the cloth step: Options(membrane='laminate')."""

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(thickness=np.array([[.125, .0625], [.125, .03125]], np.float32),
                  offset=np.array([[-.0625, .03125], [-.0625, .015625]], np.float32),
                  angle=np.array([[0., .5], [0., -.25]], np.float32), warp=2., weft=1., shear=.5)


def test_cloth_laminate_membrane():
    model, snapshot = case.panel()
    _, before, after = case.stepped(model, snapshot, membrane='laminate', parameters={'cloth_laminate': PARAMETERS})
    _, _, plain = case.stepped(model, snapshot)
    assert not after['triangle_force'].any() and not after['bending_force'].any()
    for row, count in enumerate(before['count']):
        expected = ops.reference('cloth_laminate')(
            model.reference[before['node_id'][row, :count, 0]], before['position'][row:row + 1, :count],
            before['faces'][row], **PARAMETERS, fixed=before['fixed'][row:row + 1, :count])
        assert expected.node_force.any()
        assert_allclose(after['external_force'][row, :count], plain['external_force'][row, :count]
                        + expected.node_force[0], rtol=1e-6, atol=1e-7)
    case.check_motion(before, after)
