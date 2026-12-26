"""``Options(terms=(ops.Use('mpm_convective_heat', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _values

GRID_SHAPE = np.array([3, 2, 2])
CONSTANTS = dict(area=.25, ambient=280, convection=3, solidus=320, liquidus=340, latent_heat=50)


def test_mpm_convective_heat_after_term():
    values = _values()
    enthalpy = values['particle_mass'] * np.array([600, 700, 690], np.float32)
    term = ops.Use('mpm_convective_heat', specific_heat=2, **CONSTANTS)
    result = _run(values, terms=(term,), added={'enthalpy': enthalpy.copy()})
    expected = ops.reference('mpm_convective_heat')(
        result['particle_mass'], np.full_like(result['particle_mass'], 2), enthalpy, result['particle_valid'],
        result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE, DT, **CONSTANTS)
    assert np.any(expected.particle_enthalpy != enthalpy)
    assert_array_equal(result['enthalpy'], expected.particle_enthalpy)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['liquid_fraction'], expected.liquid_fraction)
