"""cloth_thermal_metric as the membrane of the cloth step: Options(membrane='thermal_metric')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(reference_temperature=300., alpha_warp=1e-3, alpha_weft=2e-3, warp=4., weft=3., shear=1.)
TEMPERATURE = np.array([300., 340., 320., 360.], np.float32)


def test_cloth_thermal_metric_membrane():
    model, snapshot = case.panel()
    _, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='thermal_metric',
                                    parameters={'cloth_thermal_metric': PARAMETERS},
                                    fields={'cloth_temperature': TEMPERATURE})
    for row, count in enumerate(before['count']):
        live = (slice(row, row + 1), slice(None, count))
        expected = ops.reference('cloth_thermal_metric')(
            case.face_uv(case.PANEL_UV, model, before['face_id'][row]), before['position'][live], before['faces'][row],
            before['cloth_temperature'][live], **PARAMETERS)
        assert_array_equal(after['triangle_force'][row], expected.face_force[0])
    case.check_motion(before, after)
    assert_array_equal(after['cloth_temperature'], before['cloth_temperature'])
    _, _, cold = case.stepped(model, snapshot, uv=case.PANEL_UV, membrane='thermal_metric',
                              parameters={'cloth_thermal_metric': PARAMETERS}, fields={'cloth_temperature': 300.})
    assert not np.array_equal(after['triangle_force'], cold['triangle_force'])
