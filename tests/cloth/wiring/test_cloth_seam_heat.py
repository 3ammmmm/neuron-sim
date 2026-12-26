"""cloth_seam_heat as a term: heat crosses the stitched seams into cloth_temperature after each step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(length=np.array([.5, .25, .75], np.float32), resistance=.125)
USE = ops.Use('cloth_seam_heat', **CONSTANTS)
FIELDS = {'cloth_temperature': np.linspace(280, 330, 6, dtype=np.float32), 'cloth_heat_capacity': 2.}


def expected(state, model):
    temperature = state['cloth_temperature'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        seams = state['seam_id'][row]
        temperature[row, :count] = ops.reference('cloth_seam_heat')(
            state['cloth_temperature'][live], state['cloth_heat_capacity'][live], state['seam_edges'][row],
            model.binding.coordinate[seams], CONSTANTS['length'][seams], CONSTANTS['resistance'], case.DT,
            active=state['seam_active'][row:row + 1]).temperature[0]
    return {'cloth_temperature': temperature}


def test_cloth_seam_heat_term():
    model, snapshot = case.seamed()
    before, called, after = case.check_after_term(model, snapshot, USE, lambda state: expected(state, model),
                                                  fields=FIELDS)
    assert not np.array_equal(called['cloth_temperature'], before['cloth_temperature'])
    assert not np.array_equal(after['cloth_temperature'], before['cloth_temperature'])


def test_cloth_seam_heat_keeps_a_diverged_row_to_itself():
    """A row with a non-finite temperature keeps its temperatures; the other rows conduct as without it."""
    from neuron_sim.cloth.wiring import cloth_seam_heat as wiring

    model, snapshot = case.seamed()
    sim = case.attached(model, snapshot, terms=(USE,), fields=FIELDS)
    state = sim.solver('cloth').read()
    temperature = state['cloth_temperature'].copy()
    temperature[1, 0] = np.nan
    result = wiring.run(sim, state['count'], state['seam_id'], state['seam_edges'], state['seam_active'],
                        temperature, state['cloth_heat_capacity'], **CONSTANTS)
    want = expected(state, model)['cloth_temperature']
    assert_array_equal(result['temperature'][1], temperature[1])
    assert_array_equal(result['temperature'][[0, 2]], want[[0, 2]])
