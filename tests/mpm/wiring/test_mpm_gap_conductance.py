"""``Options(terms=(ops.Use('mpm_gap_conductance', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _values

GRID_SHAPE = np.array([3, 2, 2])
TEMPERATURE = np.array([[300, 400, 350]] * 2, np.float32)
MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)


def test_mpm_gap_conductance_after_term():
    values = _values()
    plain = _run(values)
    support = plain['neighbor_valid'][0] & (plain['weight'][0] > 0)
    common = np.intersect1d(plain['node_index'][0, 0][support[0]], plain['node_index'][0, 1][support[1]])
    assert common.size
    interface = np.array([[[int(common[0]), 0], [int(common[0]), 1]]], np.int32)
    constants = dict(specific_heat=2, nmaterial=2, interface=interface, gap=.01, area=.5, gap_conductivity=2,
                     contact_coefficient=10, thickness=0, conductivity=1)
    result = _run(values, terms=(ops.Use('mpm_gap_conductance', **constants),),
                  added={'temperature': TEMPERATURE.copy(), 'material_id': MATERIAL.copy()})
    expected = ops.reference('mpm_gap_conductance')(
        result['particle_mass'], np.full_like(result['particle_mass'], 2), TEMPERATURE, MATERIAL,
        result['particle_valid'], result['node_index'], result['weight'], result['neighbor_valid'], GRID_SHAPE, 2,
        np.broadcast_to(interface, (2, 1, 2, 2)).copy(), .01, .5, 2, 10, 0, 1, DT)
    assert np.any(expected.particle_temperature != TEMPERATURE)
    assert_array_equal(result['temperature'], expected.particle_temperature)
    assert_array_equal(result['material_id'], MATERIAL)
