"""``Options(terms=(ops.Use('mpm_combined_heat_boundary', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _run, _values

HEAT = np.full((12, 1, 1), 5, np.float32)
FIXED = np.zeros((12, 1, 1), bool)
FIXED[0] = True
FIXED_TEMPERATURE = np.full((12, 1, 1), 330, np.float32)


def test_mpm_combined_heat_boundary_after_term():
    values = _values()
    enthalpy = values['particle_mass'] * np.array([600, 700, 690], np.float32)
    material = np.zeros((2, 3), np.int32)
    term = ops.Use('mpm_combined_heat_boundary', specific_heat=(2,), solidus=(320,), liquidus=(340,),
                   latent_heat=(50,), heat=HEAT, fixed=FIXED, fixed_temperature=FIXED_TEMPERATURE)
    result = _run(values, terms=(term,), added={'enthalpy': enthalpy.copy(), 'material_id': material.copy()})
    tables = (np.full((2, 1), value, np.float32) for value in (2, 320, 340, 50))
    batch = (np.broadcast_to(value, (2, *value.shape)).copy() for value in (HEAT, FIXED, FIXED_TEMPERATURE))
    heat, fixed, fixed_temperature = batch
    expected = ops.reference('mpm_combined_heat_boundary')(
        result['particle_mass'], material, enthalpy, result['particle_valid'], result['node_index'], result['weight'],
        result['neighbor_valid'], *tables, heat, fixed=fixed, fixed_temperature=fixed_temperature)
    assert np.any(expected.particle_enthalpy != enthalpy)
    assert_array_equal(result['enthalpy'], expected.particle_enthalpy)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['liquid_fraction'], expected.liquid_fraction)
