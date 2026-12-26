"""``Options(stress=ops.Use('mpm_phase_stress', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values

PHASE = dict(specific_heat=2, solidus=320, liquidus=340, latent_heat=50)


def test_mpm_phase_stress_stage():
    values = _values()
    enthalpy = values['particle_mass'] * np.array([600, 685, 760], np.float32)
    stress = ops.Use('mpm_phase_stress', **PHASE, liquid_bulk=4)
    result = _run(values, stress=stress, added={'enthalpy': enthalpy.copy()})
    active = _active(result)
    velocity = ops.reference('mpm_grid_update')(
        result['grid_mass'], result['grid_momentum'], np.zeros_like(result['grid_momentum']),
        np.zeros(3, np.float32), DT)
    gradient = ops.reference('mpm_deformation_update')(
        velocity, result['node_index'], result['weight_gradient'], values['deformation_gradient'], DT, active,
        result['neighbor_valid'])[0]
    expected = ops.reference('mpm_phase_stress')(
        values['particle_mass'], *PHASE.values(), enthalpy, values['deformation_gradient'], gradient,
        np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3, 3)).copy(), np.zeros((2, 3), bool),
        values['reference_volume'], values['bulk_modulus'], values['shear_modulus'], 4, values['viscosity'],
        result['node_index'], result['weight_gradient'], active, result['neighbor_valid'],
        result['grid_mass'].shape[1])
    assert np.any(expected.grid_force != 0)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['stress'], expected.stress)
    assert_array_equal(result['pressure'], expected.pressure)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['reference_gradient'], expected.reference_gradient)
    assert_array_equal(result['has_reference'], expected.has_reference)
    assert_array_equal(result['liquid_fraction'], expected.liquid_fraction)
    assert_array_equal(result['enthalpy'], enthalpy)
    assert_array_equal(result['piola'], 0)
