"""``Options(terms=(ops.Use('mpm_contact_heat_network', ...),))`` after the MPM advance."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _sim, _values

GRID_SHAPE = np.array([3, 2, 2])
TEMPERATURE = np.array([[300, 400, 350]] * 2, np.float32)
MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)
RESISTANCE = np.array([[np.inf, 4], [4, np.inf]], np.float32)


def test_mpm_contact_heat_network_after_term():
    values = _values()
    term = ops.Use('mpm_contact_heat_network', specific_heat=2, resistance=RESISTANCE, rounds=2, conductance=.5)
    result = _run(values, terms=(term,), added={'temperature': TEMPERATURE.copy(), 'material_id': MATERIAL.copy()})
    assert result['contact_heat_history'].shape == (2, 12, 2, 2)
    expected = ops.reference('mpm_contact_heat_network')(
        result['particle_mass'], np.full_like(result['particle_mass'], 2), TEMPERATURE, MATERIAL,
        result['particle_valid'], result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE,
        RESISTANCE, DT, 2, conductance=.5, history=np.zeros((2, 12, 2, 2), np.float32))
    assert np.any(expected.history != 0)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['contact_heat_history'], expected.history)


def test_mpm_contact_heat_network_needs_resistance():
    sim = _sim()
    with pytest.raises(ValueError, match='resistance'):
        sim.attach(ns.mpm.Options(state=_values(), terms=(ops.Use('mpm_contact_heat_network', specific_heat=2,
                                                                  rounds=2, conductance=.5),)))
