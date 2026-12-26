"""cloth_dissipation_heat as a term: membrane damping work heats cloth_temperature after each step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(warp=.5, weft=.25, shear=.125, reference_temperature=300., alpha_warp=1e-3, alpha_weft=2e-3)
USE = ops.Use('cloth_dissipation_heat', **CONSTANTS)
FIELDS = {'cloth_temperature': 300., 'cloth_heat_capacity': .01}


def expected(model, state):
    temperature = state['cloth_temperature'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        temperature[row, :count] = ops.reference('cloth_dissipation_heat')(
            case.face_uv(case.PANEL_UV, model, state['face_id'][row]), state['position'][live],
            state['velocity'][live], state['faces'][row], state['cloth_temperature'][live],
            state['cloth_heat_capacity'][live], case.DT, **CONSTANTS).temperature[0]
    return {'cloth_temperature': temperature}


def test_cloth_dissipation_heat_term():
    model, snapshot = case.panel()
    _, called, after = case.check_after_term(model, snapshot, USE, lambda state: expected(model, state),
                                             uv=case.PANEL_UV, fields=FIELDS)
    assert (called['cloth_temperature'] > 300).any()
    assert (after['cloth_temperature'] > 300).any()


def test_cloth_dissipation_heat_keeps_a_diverged_row_to_itself():
    """A row with a non-finite position keeps its temperatures; the other rows heat as without it."""
    from neuron_sim.cloth.wiring import cloth_dissipation_heat as wiring

    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, terms=(USE,), uv=case.PANEL_UV, fields=FIELDS)
    state = sim.solver('cloth').read()
    position = state['position'].copy()
    position[1, 1, 0] = np.nan
    result = wiring.run(sim, state['count'], state['face_id'], state['faces'], position, state['velocity'],
                        state['cloth_temperature'], state['cloth_heat_capacity'], **CONSTANTS)
    want = expected(model, state)['cloth_temperature']
    assert_array_equal(result['temperature'][1], state['cloth_temperature'][1])
    assert_array_equal(result['temperature'][[0, 2]], want[[0, 2]])
    assert np.isfinite(result['temperature']).all()
