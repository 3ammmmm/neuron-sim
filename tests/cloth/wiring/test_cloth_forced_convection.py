"""cloth_forced_convection as a term: wind cools cloth_temperature after each step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(wind=(1., 0., 0.), ambient=280., still_coeff=5., speed_coeff=2.)
USE = ops.Use('cloth_forced_convection', **CONSTANTS)
FIELDS = {'cloth_temperature': 300., 'cloth_heat_capacity': 10.}


def expected(state):
    temperature = state['cloth_temperature'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        temperature[row, :count] = ops.reference('cloth_forced_convection')(
            state['position'][live], state['velocity'][live], state['faces'][row], state['cloth_temperature'][live],
            state['cloth_heat_capacity'][live], CONSTANTS['wind'], CONSTANTS['ambient'], CONSTANTS['still_coeff'],
            CONSTANTS['speed_coeff'], case.DT).temperature[0]
    return {'cloth_temperature': temperature}


def test_cloth_forced_convection_term():
    model, snapshot = case.panel()
    _, called, after = case.check_after_term(model, snapshot, USE, expected, fields=FIELDS)
    assert (called['cloth_temperature'] < 300).all()
    assert (after['cloth_temperature'] < 300).all()


def test_cloth_forced_convection_keeps_a_diverged_row_to_itself():
    """A row with a non-finite velocity keeps its temperatures; the other rows cool as without it."""
    from neuron_sim.cloth.wiring import cloth_forced_convection as wiring

    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, terms=(USE,), fields=FIELDS)
    state = sim.solver('cloth').read()
    velocity = state['velocity'].copy()
    velocity[1, 0, 0] = np.nan
    result = wiring.run(sim, state['count'], state['face_id'], state['faces'], state['position'], velocity,
                        state['cloth_temperature'], state['cloth_heat_capacity'], **CONSTANTS)
    want = expected(state)['cloth_temperature']
    assert_array_equal(result['temperature'][1], state['cloth_temperature'][1])
    assert_array_equal(result['temperature'][[0, 2]], want[[0, 2]])
    assert (want[[0, 2]] < 300).all()
