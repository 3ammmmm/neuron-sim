"""``Options(particle_terms=(ops.Use('mpm_return_energy_limit', budget=...),))`` before the advection."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values


def test_mpm_return_energy_limit_term():
    values = _values()
    budget = np.zeros(1, np.float32)
    result = _run(values, particle_terms=(ops.Use('mpm_return_energy_limit', budget=budget),))
    active = _active(result)
    gathered = ops.reference('mpm_grid_to_particle')(
        result['grid_velocity'], result['node_index'], result['weight'], active, result['neighbor_valid'])
    mass = values['particle_mass']
    limited = ops.reference('mpm_return_energy_limit')(
        gathered, mass, np.zeros(mass.shape, np.int32), active, np.zeros((len(mass), 1), np.float32))
    assert limited.limited[0, 0]
    assert_array_equal(result['particle_velocity_new'], limited.velocity)
    assert_array_equal(result['particle_position'], ops.reference('mpm_particle_advection')(
        values['particle_position'], limited.velocity, DT, active))
