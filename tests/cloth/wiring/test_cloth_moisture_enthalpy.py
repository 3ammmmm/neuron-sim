"""cloth_moisture_enthalpy as a term: water wicks along the cloth edges with its heat after each step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(dry_mass=.05, dry_heat_capacity=1., water_specific_heat=4180., conductance=.5)
USE = ops.Use('cloth_moisture_enthalpy', **CONSTANTS)
FIELDS = {'cloth_water': np.array([.02, 0., .01, 0.], np.float32),
          'cloth_temperature': np.array([300., 320., 310., 290.], np.float32)}


def edges(faces):
    pairs = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    return np.unique(np.sort(pairs, axis=1), axis=0)


def expected(state):
    water, temperature = state['cloth_water'].copy(), state['cloth_temperature'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        result = ops.reference('cloth_moisture_enthalpy')(
            edges(state['faces'][row]), state['cloth_water'][live], state['cloth_temperature'][live],
            *CONSTANTS.values(), case.DT)
        water[row, :count], temperature[row, :count] = result.water_mass[0], result.temperature[0]
    return {'cloth_water': water, 'cloth_temperature': temperature}


def test_cloth_moisture_enthalpy_term():
    model, snapshot = case.panel()
    before, called, _ = case.check_after_term(model, snapshot, USE, expected, fields=FIELDS)
    assert not np.array_equal(called['cloth_water'], before['cloth_water'])
    assert not np.array_equal(called['cloth_temperature'], before['cloth_temperature'])
    assert np.allclose(called['cloth_water'].sum(axis=1), before['cloth_water'].sum(axis=1))


def test_cloth_moisture_enthalpy_keeps_a_diverged_row_to_itself():
    """A row with a non-finite temperature keeps its water and temperatures; the other rows wick as without it."""
    from neuron_sim.cloth.wiring import cloth_moisture_enthalpy as wiring

    model, snapshot = case.panel()
    sim = case.attached(model, snapshot, terms=(USE,), fields=FIELDS)
    state = sim.solver('cloth').read()
    temperature = state['cloth_temperature'].copy()
    temperature[1, 0] = np.nan
    result = wiring.run(sim, state['count'], state['node_id'], state['faces'], state['cloth_water'], temperature,
                        **CONSTANTS)
    want = expected(state)
    assert_array_equal(result['water'][1], state['cloth_water'][1])
    assert_array_equal(result['temperature'][1], temperature[1])
    for name, field in (('water', 'cloth_water'), ('temperature', 'cloth_temperature')):
        assert_array_equal(result[name][[0, 2]], want[field][[0, 2]])
