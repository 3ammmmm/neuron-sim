"""``Options(grid_solve=ops.Use('mpm_porosity_evolution', ...))``: solid and pore fluid fields with Darcy drag."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _sim, _values
from tests.mpm.wiring.test_mpm_multimaterial import phase_free, phase_gather, phase_mean

MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)
SOLID = dict(reference_porosity=.3, reference_permeability=.01, porosity_min=.05, porosity_max=.9)


def test_mpm_porosity_evolution_grid_solve():
    values = _values()
    values['particle_velocity'][:, 1] += np.array([.5, 0, 0], values['particle_velocity'].dtype)
    plain = _run(values)
    result = _run(values, grid_solve=ops.Use('mpm_porosity_evolution', **SOLID, viscosity=1),
                  added={'material_id': MATERIAL.copy()})
    porous = ops.reference('mpm_porosity_evolution')(
        values['particle_mass'], values['particle_velocity'], MATERIAL, result['node_index'], result['weight'],
        result['grid_mass'].shape[1], values['reference_volume'], values['volume_ratio'], *SOLID.values(), 1, DT,
        _active(result), result['neighbor_valid'])
    mass, momentum, impulse = porous[5], porous[6], porous[7]
    assert np.any(impulse != 0)
    velocity = phase_free(values, result, mass, momentum + impulse)
    assert_array_equal(result['grid_velocity'], phase_mean(mass, velocity))
    assert_array_equal(result['particle_velocity_new'], phase_gather(result, velocity, MATERIAL))
    assert_array_equal(result['porosity'], porous[0])
    assert_array_equal(result['free_velocity'], plain['free_velocity'])


def test_mpm_porosity_evolution_is_not_a_particle_term():
    sim = _sim()
    with pytest.raises(ValueError, match='not a value of particle_terms'):
        sim.attach(ns.mpm.Options(state=_values(), particle_terms=(ops.Use('mpm_porosity_evolution', **SOLID,
                                                                          viscosity=1),),
                                  added={'material_id': MATERIAL.copy()}))
