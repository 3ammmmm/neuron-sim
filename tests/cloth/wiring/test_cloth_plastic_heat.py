"""cloth_plastic_heat as a term: plastic stretching updates cloth_plastic_strain and heats cloth_temperature."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(stiffness=(4., 3., 1.), yield_strain=(.01, .02, .01), heat_fraction=.9)
USE = ops.Use('cloth_plastic_heat', **CONSTANTS)
FIELDS = {'cloth_temperature': 300., 'cloth_heat_capacity': .01}


def expected(model, state):
    temperature, history = state['cloth_temperature'].copy(), state['cloth_plastic_strain'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        result = ops.reference('cloth_plastic_heat')(
            case.face_uv(case.PANEL_UV, model, state['face_id'][row]), state['position'][live], state['faces'][row],
            state['cloth_temperature'][live], state['cloth_heat_capacity'][live], **CONSTANTS,
            plastic_strain=state['cloth_plastic_strain'][row:row + 1])
        temperature[row, :count] = result.temperature[0]
        history[row] = result.plastic_strain[0]
    return {'cloth_temperature': temperature, 'cloth_plastic_strain': history}


def test_cloth_plastic_heat_term():
    model, snapshot = case.panel()
    before, called, _ = case.check_after_term(model, snapshot, USE, lambda state: expected(model, state),
                                              uv=case.PANEL_UV, fields=FIELDS)
    assert not before['cloth_plastic_strain'].any()
    assert (called['cloth_plastic_strain'] > 0).any()
    assert (called['cloth_temperature'] > 300).any()


def test_cloth_plastic_heat_keeps_a_diverged_row_to_itself():
    """A row with a non-finite position keeps its temperatures and plastic strains; the other rows are updated
    as without it, and the next call still runs (no non-finite history is stored)."""
    from neuron_sim.cloth.wiring import cloth_plastic_heat as wiring

    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, terms=(USE,), uv=case.PANEL_UV, fields=FIELDS)
    state = sim.solver('cloth').read()
    position = state['position'].copy()
    position[1, 1, 0] = np.nan
    result = wiring.run(sim, state['count'], state['face_id'], state['faces'], position, state['cloth_temperature'],
                        state['cloth_heat_capacity'], state['cloth_plastic_strain'], **CONSTANTS)
    want = expected(model, state)
    assert_array_equal(result['temperature'][1], state['cloth_temperature'][1])
    assert_array_equal(result['plastic_strain'][1], state['cloth_plastic_strain'][1])
    for name, field in (('temperature', 'cloth_temperature'), ('plastic_strain', 'cloth_plastic_strain')):
        assert_array_equal(result[name][[0, 2]], want[field][[0, 2]])
    assert np.isfinite(result['plastic_strain']).all()
