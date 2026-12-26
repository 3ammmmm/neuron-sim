"""cloth_directional_bend as the hinge force of the cloth step: Options(bending='directional')."""

from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

HINGE_UV = case.PANEL_UV[[[0, 1, 2], [1, 0, 3]]][None]


def test_cloth_directional_bend_hinges():
    model, snapshot = case.panel()
    _, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, bending='directional',
                                    parameters={'cloth_directional_bend': dict(warp=2., weft=.5)})
    for row, count in enumerate(before['count']):
        expected = ops.reference('cloth_directional_bend')(
            HINGE_UV[before['hinge_id'][row]], before['position'][row:row + 1, :count], before['hinges'][row],
            2., .5, rest_angle=after['rest_angle'][row:row + 1], active=before['active'][row:row + 1])
        # case.panel lifts node 3 by -.5, 0 and .5: the middle row is a flat hinge at its rest angle, no force.
        assert expected.force.any() == bool(before['position'][row, 3, 2])
        assert_array_equal(after['bending_force'][row], expected.force[0])
    case.check_motion(before, after)
