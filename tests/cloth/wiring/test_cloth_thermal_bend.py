"""cloth_thermal_bend as the hinge force of the cloth step: Options(bending='thermal')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(thickness=.01, alpha_warp=1e-4, alpha_weft=2e-4, stiffness=2.)
TOP = np.array([300., 340., 320., 360.], np.float32)


def stepped(back):
    model, snapshot = case.panel()
    return model, *case.stepped(model, snapshot, uv=case.PANEL_UV, bending='thermal',
                                parameters={'cloth_thermal_bend': PARAMETERS},
                                fields={'cloth_temperature': TOP, 'cloth_temperature_back': back})[1:]


def test_cloth_thermal_bend_hinges():
    model, before, after = stepped(300.)
    for row, count in enumerate(before['count']):
        live = (slice(row, row + 1), slice(None, count))
        expected = ops.reference('cloth_thermal_bend')(
            case.PANEL_UV[before['node_id'][row, :count, 0]], before['position'][live], before['hinges'][row],
            before['cloth_temperature'][live], before['cloth_temperature_back'][live], PARAMETERS['thickness'],
            PARAMETERS['alpha_warp'], PARAMETERS['alpha_weft'], rest_angle=after['rest_angle'][row:row + 1],
            stiffness=PARAMETERS['stiffness'], active=before['active'][row:row + 1])
        assert expected.force.any()
        assert_array_equal(after['bending_force'][row], expected.force[0])
    case.check_motion(before, after)
    _, _, even = stepped(TOP)
    assert not np.array_equal(after['bending_force'], even['bending_force'])
