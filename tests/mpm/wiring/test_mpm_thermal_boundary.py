"""``Options(terms=(ops.Use('mpm_thermal_boundary', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _values

GRID_SHAPE = np.array([3, 2, 2])
SPECIFIC_ENERGY = np.array([[600, 800, 700]] * 2, np.float32)
FACES = dict(area=1, flux=.25, convection=.5, ambient=280, fixed=False, fixed_temperature=0)


def test_mpm_thermal_boundary_after_term():
    values = _values()
    term = ops.Use('mpm_thermal_boundary', specific_heat=2, conductance=.5, **FACES)
    result = _run(values, terms=(term,), added={'specific_energy': SPECIFIC_ENERGY.copy()})
    mass = result['particle_mass']
    expected = ops.reference('mpm_thermal_boundary')(
        mass, np.full_like(mass, 2), mass * SPECIFIC_ENERGY, result['particle_valid'], result['node_index'],
        result['weight'], result['neighbor_valid'], GRID_SHAPE, .5, DT, **FACES)
    energy = np.divide(expected.particle_energy, mass, out=SPECIFIC_ENERGY.copy(), where=mass > 0)
    assert np.any(energy != SPECIFIC_ENERGY)
    assert_array_equal(result['specific_energy'], energy)
