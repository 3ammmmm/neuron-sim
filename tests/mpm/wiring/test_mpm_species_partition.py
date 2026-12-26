"""``Options(terms=(ops.Use('mpm_species_partition', ...),))`` after the MPM advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _run, _values

GRID_SHAPE = np.array([3, 2, 2])
MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)
FRACTION = np.array([[.4, .2, 0]] * 2, np.float32)


def test_mpm_species_partition_after_term():
    values = _values()
    plain = _run(values)
    result = _run(values, terms=(ops.Use('mpm_species_partition', partition_ratio=2, transfer_coefficient=.5),),
                  added={'material_id': MATERIAL.copy(), 'species_fraction': FRACTION.copy()})
    for name, value in plain.items():
        assert_array_equal(result[name], value, err_msg=name)
    expected = ops.reference('mpm_species_partition')(
        result['particle_mass'], FRACTION, MATERIAL, result['particle_valid'], result['node_index'], result['weight'],
        result['neighbor_valid'], GRID_SHAPE, 2, .5, DT)
    assert np.any(expected.particle_fraction != FRACTION)
    assert_array_equal(result['species_fraction'], expected.particle_fraction)
