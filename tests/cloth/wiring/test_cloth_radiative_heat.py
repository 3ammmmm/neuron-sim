"""cloth_radiative_heat as a term: grey-body radiation warms cloth_temperature after each step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(emissivity=.8, radiation_temperature=350.)
USE = ops.Use('cloth_radiative_heat', **CONSTANTS)
FIELDS = {'cloth_temperature': 300., 'cloth_heat_capacity': 10.}


def expected(state):
    temperature = state['cloth_temperature'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        temperature[row, :count] = ops.reference('cloth_radiative_heat')(
            state['position'][live], state['faces'][row], state['cloth_temperature'][live], **CONSTANTS,
            heat_capacity=state['cloth_heat_capacity'][live], dt=case.DT).temperature[0]
    return {'cloth_temperature': temperature}


def test_cloth_radiative_heat_term():
    model, snapshot = case.panel()
    _, called, after = case.check_after_term(model, snapshot, USE, expected, fields=FIELDS)
    assert (called['cloth_temperature'] > 300).all()
    assert (after['cloth_temperature'] > 300).all()


def test_cloth_radiative_heat_keeps_a_diverged_row_to_itself():
    """A row with a non-finite position keeps its temperatures; the other rows radiate as without it."""
    from neuron_sim.cloth.wiring import cloth_radiative_heat as wiring

    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, terms=(USE,), fields=FIELDS)
    state = sim.solver('cloth').read()
    position = state['position'].copy()
    position[1, 0, 0] = np.nan
    result = wiring.run(sim, state['count'], state['face_id'], state['faces'], position, state['cloth_temperature'],
                        state['cloth_heat_capacity'], **CONSTANTS)
    want = expected(state)['cloth_temperature']
    assert_array_equal(result['temperature'][1], state['cloth_temperature'][1])
    assert_array_equal(result['temperature'][[0, 2]], want[[0, 2]])
    assert (want[[0, 2]] > 300).all()
