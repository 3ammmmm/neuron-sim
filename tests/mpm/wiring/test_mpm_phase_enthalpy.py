"""``Options(terms=(ops.Use('mpm_phase_enthalpy', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _values

GRID_SHAPE = np.array([3, 2, 2])


def test_mpm_phase_enthalpy_after_term():
    values = _values()
    enthalpy = values['particle_mass'] * np.array([600, 700, 690], np.float32)
    plain = _run(values)
    term = ops.Use('mpm_phase_enthalpy', specific_heat=2, solidus=320, liquidus=340, latent_heat=50, conductance=.5,
                   boundary_power=0)
    result = _run(values, terms=(term,), added={'enthalpy': enthalpy.copy()})
    for name, value in plain.items():
        assert_array_equal(result[name], value, err_msg=name)
    mass = result['particle_mass']
    expected = ops.reference('mpm_phase_enthalpy')(
        mass, *(np.full_like(mass, value) for value in (2, 320, 340, 50)), enthalpy, result['particle_valid'],
        result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE, .5, DT, boundary_power=0)
    assert np.any(expected.particle_enthalpy != enthalpy)
    assert_array_equal(result['enthalpy'], expected.particle_enthalpy)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['liquid_fraction'], expected.liquid_fraction)
