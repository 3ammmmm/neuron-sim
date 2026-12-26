"""``Options(force_terms=(ops.Use('mpm_plastic_heat', ...),))`` after the J2 plastic stress."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _run, _sim, _values

GRID_SHAPE = np.array([3, 2, 2])
ENERGY = np.array([[600, 800, 700]] * 2, np.float32)
PLASTIC = ops.Use('mpm_deviatoric_plasticity', yield_stress=.01, hardening_modulus=.5)


def test_mpm_plastic_heat_term():
    values = _values()
    term = ops.Use('mpm_plastic_heat', heat_fraction=.9, specific_heat=2)
    result = _run(values, stress=PLASTIC, force_terms=(term,), added={'specific_energy': ENERGY.copy()})
    mass = values['particle_mass']
    expected = ops.reference('mpm_plastic_heat')(
        np.zeros_like(result['plastic_strain']), result['plastic_strain'], result['stress'],
        values['reference_volume'] * values['volume_ratio'], .9, mass, np.full_like(mass, 2), mass * ENERGY,
        _active(result), result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE)
    energy = np.divide(expected.particle_energy, mass, out=ENERGY.copy(), where=mass > 0)
    assert np.any(expected.dissipation > 0)
    assert_array_equal(result['specific_energy'], energy)
    plastic = _run(values, stress=PLASTIC)
    assert_array_equal(result['grid_force'], plastic['grid_force'])


def test_mpm_plastic_heat_needs_plastic_stress():
    import neuron_sim as ns

    sim = _sim()
    with pytest.raises(ValueError, match='mpm_deviatoric_plasticity'):
        sim.attach(ns.mpm.Options(
            state=_values(), force_terms=(ops.Use('mpm_plastic_heat', heat_fraction=.9, specific_heat=2),)))
