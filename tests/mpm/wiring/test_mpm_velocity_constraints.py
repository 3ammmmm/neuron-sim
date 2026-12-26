"""``Options(velocity_terms=(ops.Use('mpm_velocity_constraints', ...),))``: a vertical wall constraint."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _run, _values


def test_mpm_velocity_constraints_term():
    values = _values()
    nnode = values['grid_position'].shape[1]
    constants = dict(direction=np.array([[0, 0, 1]], np.float32), wall_velocity=np.zeros((1, 3), np.float32),
                     enabled=np.ones((nnode, 1), bool))
    result = _run(values, velocity_terms=(ops.Use('mpm_velocity_constraints', **constants),))
    mass = result['grid_mass']
    projection = ops.reference('mpm_velocity_constraints')(
        mass, mass[..., None] * result['free_velocity'], constants['direction'], constants['wall_velocity'],
        np.broadcast_to(constants['enabled'], (len(mass), nnode, 1)).copy(), result['node_index'], result['weight'],
        _active(result), result['neighbor_valid'])
    assert_array_equal(result['grid_velocity'], projection.velocity)
    assert_array_equal(result['grid_velocity'][..., 2][mass > 0], 0)
    assert_array_equal(result['impulse'], projection.impulse)
