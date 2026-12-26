"""``Options(stress=ops.Use('mpm_gas_energy', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _run, _values

ENERGY = np.array([[600, 800, 700]] * 2, np.float32)


def test_mpm_gas_energy_stage():
    values = _values()
    stress = ops.Use('mpm_gas_energy', specific_heat=2, gamma=1.4, external_heat=.5)
    result = _run(values, stress=stress, added={'specific_energy': ENERGY.copy()})
    gas = ops.reference('mpm_gas_energy')
    before = values['reference_volume'] * values['volume_ratio']
    stencil = (result['node_index'], result['weight_gradient'], _active(result), result['neighbor_valid'],
               result['grid_mass'].shape[1])
    first = gas(values['particle_mass'], before, before, ENERGY, 2, 1.4, 0, *stencil)
    final = gas(values['particle_mass'], before, values['reference_volume'] * result['volume_ratio'], ENERGY, 2,
                1.4, .5, *stencil)
    assert np.any(first.grid_force != 0)
    assert np.any(final.specific_energy != ENERGY)
    assert_array_equal(result['grid_force'], first.grid_force)
    assert_array_equal(result['material_valid'], first.valid)
    assert_array_equal(result['specific_energy'], final.specific_energy)
    assert_array_equal(result['pressure'], final.pressure)
    assert_array_equal(result['piola'], 0)
