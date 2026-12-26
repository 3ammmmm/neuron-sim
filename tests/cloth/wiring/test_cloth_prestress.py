"""cloth_prestress as the membrane of the cloth step: Options(membrane='prestress')."""

from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(warp=2., weft=1.5, shear=.5, warp_scale=.875, weft_scale=1.125, initial_shear=.0625)


def test_cloth_prestress_membrane():
    model, snapshot = case.panel()
    _, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='prestress',
                                    parameters={'cloth_prestress': PARAMETERS})
    for row, count in enumerate(before['count']):
        order = before['face_id'][row]
        expected = ops.reference('cloth_prestress')(
            case.face_uv(case.PANEL_UV, model, order), before['position'][row:row + 1, :count], before['faces'][row],
            **PARAMETERS, fixed=before['fixed'][row:row + 1, :count])
        assert expected.face_force.any()
        assert_array_equal(after['triangle_force'][row], expected.face_force[0])
    case.check_motion(before, after)
