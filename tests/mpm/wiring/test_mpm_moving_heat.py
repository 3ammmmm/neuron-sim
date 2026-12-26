"""``Options(terms=(ops.Use('mpm_moving_heat', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _sim, _values

START = np.array([[0, 0, 0]], np.float32)
VELOCITY = np.array([[.5, 0, 0]], np.float32)
TABLES = dict(specific_heat=(2,), solidus=(320,), liquidus=(340,), latent_heat=(50,))


def test_mpm_moving_heat_after_term():
    values = _values()
    enthalpy = values['particle_mass'] * np.array([600, 700, 690], np.float32)
    material = np.zeros((2, 3), np.int32)
    term = ops.Use('mpm_moving_heat', **TABLES, start=START, velocity=VELOCITY, radius=(2,), power=(10,),
                   material_mask=[[True]])
    sim = _sim()
    sim.attach(ns.mpm.Options(state=values, terms=(term,),
                              added={'enthalpy': enthalpy.copy(), 'material_id': material.copy()}))
    sim.step()
    result = sim.solver('mpm').read()
    time = np.asarray(sim.read('time')['time'], np.float32)[:, None, None]
    expected = ops.reference('mpm_moving_heat')(
        result['particle_position'], result['particle_mass'], result['volume'], material, result['particle_valid'],
        enthalpy, *(np.asarray(value, np.float32) for value in TABLES.values()), START + VELOCITY * (time - DT),
        START + VELOCITY * time, np.full((2, 1), 2, np.float32), np.full((2, 1), 10, np.float32),
        np.ones((2, 1, 1), bool), DT)
    assert np.any(expected.particle_enthalpy != enthalpy)
    assert_array_equal(result['enthalpy'], expected.particle_enthalpy)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['liquid_fraction'], expected.liquid_fraction)
