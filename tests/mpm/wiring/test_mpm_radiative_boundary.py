"""``Options(terms=(ops.Use('mpm_radiative_boundary', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _values

GRID_SHAPE = np.array([3, 2, 2])
TEMPERATURE = np.array([[300, 400, 350]] * 2, np.float32)


def test_mpm_radiative_boundary_after_term():
    values = _values()
    exposure = np.array([[1, .5, 0]] * 2, np.float32)
    term = ops.Use('mpm_radiative_boundary', specific_heat=2, area=.25, emissivity=.8, ambient=280,
                   exposure=exposure)
    result = _run(values, terms=(term,), added={'temperature': TEMPERATURE.copy()})
    expected = ops.reference('mpm_radiative_boundary')(
        result['particle_mass'], np.full_like(result['particle_mass'], 2), TEMPERATURE, result['particle_valid'],
        result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE, DT, area=.25,
        emissivity=.8, ambient=280, exposure=exposure)
    assert np.any(expected.particle_temperature != TEMPERATURE)
    assert_array_equal(result['temperature'], expected.particle_temperature)
