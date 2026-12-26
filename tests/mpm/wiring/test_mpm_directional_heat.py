"""``Options(terms=(ops.Use('mpm_directional_heat', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _values

GRID_SHAPE = np.array([3, 2, 2])
TEMPERATURE = np.array([[300, 400, 350]] * 2, np.float32)
AXES = np.broadcast_to(np.array([[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]], np.float32), (2, 3, 3, 3)).copy()


def test_mpm_directional_heat_after_term():
    values = _values()
    conductivity = (2, .5, 1)
    result = _run(values, terms=(ops.Use('mpm_directional_heat', specific_heat=2, conductivity=conductivity),),
                  added={'temperature': TEMPERATURE.copy(), 'reference_axes': AXES.copy()})
    specific = np.full_like(result['particle_mass'], 2)
    grid_temperature = ops.reference('mpm_heat_transfer')(
        result['particle_mass'], specific, TEMPERATURE, result['particle_valid'], result['node_index'],
        result['weight'], result['neighbor_valid'], GRID_SHAPE, 0, np.float32(0)).grid_temperature
    expected = ops.reference('mpm_directional_heat')(
        grid_temperature, result['particle_mass'], specific, TEMPERATURE, result['particle_valid'],
        result['node_index'], result['weight'], result['weight_gradient'], result['neighbor_valid'],
        result['deformation_gradient'], result['reference_volume'], AXES, conductivity, DT)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['reference_axes'], AXES)
