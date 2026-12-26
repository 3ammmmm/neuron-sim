"""cloth_orthotropic as the membrane of the cloth step: Options(membrane='orthotropic')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(warp=np.array([2., 3.], np.float32), weft=1.5, shear=.5)


def test_cloth_orthotropic_membrane():
    model, snapshot = case.panel()
    _, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='orthotropic',
                                    parameters={'cloth_orthotropic': PARAMETERS})
    membrane = ops.reference('cloth_orthotropic')
    for row, count in enumerate(before['count']):
        order = before['face_id'][row]
        expected = membrane(case.face_uv(case.PANEL_UV, model, order), before['position'][row:row + 1, :count],
                            before['faces'][row], PARAMETERS['warp'][order], 1.5, .5)
        assert expected.force.any()
        assert_array_equal(after['triangle_force'][row], expected.force[0])
    case.check_motion(before, after)


def test_cloth_orthotropic_membrane_in_slot_order():
    model, snapshot = case.seamed()
    parameters = dict(warp=np.array([1., 2., 3., 4.], np.float32), weft=2., shear=1.)
    _, before, after = case.stepped(model, snapshot, uv=case.SEAMED_UV, membrane='orthotropic',
                                    parameters={'cloth_orthotropic': parameters})
    membrane = ops.reference('cloth_orthotropic')
    for row, count in enumerate(before['count']):
        order = before['face_id'][row]
        expected = membrane(case.face_uv(case.SEAMED_UV, model, order), before['position'][row:row + 1, :count],
                            before['faces'][row], parameters['warp'][order], 2., 1.)
        assert_array_equal(after['triangle_force'][row], expected.force[0])
    case.check_motion(before, after)
