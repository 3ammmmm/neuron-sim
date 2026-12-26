"""``Options(terms=(ops.Use('mpm_thermal_subcycle', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _values

GRID_SHAPE = np.array([3, 2, 2])
FACES = dict(power=1, area=1, flux=0, convection=.5, ambient=280, fixed=False, fixed_temperature=0)


def test_mpm_thermal_subcycle_after_term():
    values = _values()
    enthalpy = values['particle_mass'] * np.array([600, 700, 690], np.float32)
    term = ops.Use('mpm_thermal_subcycle', specific_heat=2, solidus=320, liquidus=340, latent_heat=50,
                   conductance=.5, substeps=3, **FACES)
    result = _run(values, terms=(term,), added={'enthalpy': enthalpy.copy()})
    mass = result['particle_mass']
    expected = ops.reference('mpm_thermal_subcycle')(
        mass, *(np.full_like(mass, value) for value in (2, 320, 340, 50)), enthalpy, result['particle_valid'],
        result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE, .5,
        np.full(3, DT / 3, np.float32), **FACES, history=np.zeros_like(mass))
    assert np.any(expected.history != 0)
    assert_array_equal(result['enthalpy'], expected.particle_enthalpy)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['liquid_fraction'], expected.liquid_fraction)
    assert_array_equal(result['subcycle_history'], expected.history)
