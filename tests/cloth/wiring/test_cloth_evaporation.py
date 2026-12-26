"""cloth_evaporation as a term: the cloth dries and cools after each step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(humidity=(.2, .4), transfer=.5, latent_heat=2.4e6)
USE = ops.Use('cloth_evaporation', **CONSTANTS)
FIELDS = {'cloth_water': np.array([.01, .02, 0., .005], np.float32), 'cloth_temperature': 300.,
          'cloth_heat_capacity': 10.}


def expected(state):
    water, temperature = state['cloth_water'].copy(), state['cloth_temperature'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        result = ops.reference('cloth_evaporation')(
            state['position'][live], state['faces'][row], state['cloth_water'][live], state['cloth_temperature'][live],
            state['cloth_heat_capacity'][live], *CONSTANTS.values(), case.DT)
        water[row, :count], temperature[row, :count] = result.water_mass[0], result.temperature[0]
    return {'cloth_water': water, 'cloth_temperature': temperature}


def test_cloth_evaporation_term():
    model, snapshot = case.panel()
    before, called, _ = case.check_after_term(model, snapshot, USE, expected, fields=FIELDS)
    assert (called['cloth_water'] <= before['cloth_water']).all()
    assert (called['cloth_water'] < before['cloth_water']).any()
    assert (called['cloth_temperature'] < 300).any()


def test_cloth_evaporation_keeps_a_diverged_row_to_itself():
    """A row with a non-finite position keeps its water and temperatures; the other rows dry as without it."""
    from neuron_sim.cloth.wiring import cloth_evaporation as wiring

    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, terms=(USE,), fields=FIELDS)
    state = sim.solver('cloth').read()
    position = state['position'].copy()
    position[1, 0, 0] = np.nan
    result = wiring.run(sim, state['count'], state['face_id'], state['faces'], position, state['cloth_water'],
                        state['cloth_temperature'], state['cloth_heat_capacity'], **CONSTANTS)
    want = expected(state)
    for name, field in (('water', 'cloth_water'), ('temperature', 'cloth_temperature')):
        assert_array_equal(result[name][1], state[field][1])
        assert_array_equal(result[name][[0, 2]], want[field][[0, 2]])
    assert np.isfinite(result['water']).all() and np.isfinite(result['temperature']).all()
