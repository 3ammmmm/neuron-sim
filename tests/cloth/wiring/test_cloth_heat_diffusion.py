"""cloth_heat_diffusion as a term: in-plane conduction evens out cloth_temperature after each step."""

import numpy as np

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(warp=.2, weft=.1, thickness=1e-3, heat_capacity=1e3)
USE = ops.Use('cloth_heat_diffusion', **CONSTANTS)
FIELDS = {'cloth_temperature': np.array([300., 310., 320., 330.], np.float32)}


def expected(model, state):
    temperature = state['cloth_temperature'].copy()
    for row, count in enumerate(state['count']):
        temperature[row, :count] = ops.reference('cloth_heat_diffusion')(
            case.face_uv(case.PANEL_UV, model, state['face_id'][row]), state['faces'][row], CONSTANTS['warp'],
            CONSTANTS['weft'], CONSTANTS['thickness'], CONSTANTS['heat_capacity'],
            state['cloth_temperature'][row:row + 1, :count], case.DT).temperature[0]
    return {'cloth_temperature': temperature}


def test_cloth_heat_diffusion_term():
    model, snapshot = case.panel()
    before, called, _ = case.check_after_term(model, snapshot, USE, lambda state: expected(model, state),
                                              uv=case.PANEL_UV, fields=FIELDS)
    assert not np.array_equal(called['cloth_temperature'], before['cloth_temperature'])
    assert np.ptp(called['cloth_temperature'], axis=1).max() < np.ptp(before['cloth_temperature'], axis=1).max()
