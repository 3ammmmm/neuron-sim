"""fem_tangent_action on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_tangent_action as simulator
from unittest.mock import patch

import numpy as np

from tests.support.chip_mirror import device_only, on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 1), (129, 2), (4096, 1)])
def test_runtime_frames(count, group):
    """``simulator.test_runtime_frames`` with the launches counted on the device instead of in ``nki.simulate``."""
    from neuron_sim.fem.material.fem_tangent_action import kernel

    program = kernel.build(simulator.REFERENCE, simulator.TETS, G=group)
    args = simulator.frame(count)
    previous = None
    for step in range(3):
        if step == 1:
            args[1][-1, 3, 0] += .25
        if step == 2:
            args[0][-1, 1, 2] -= .375
        expected = simulator.numpy_ref(simulator.REFERENCE, simulator.TETS, *args)
        with patch('neuron_sim.fem.material.fem_tangent_action.reference.fem_tangent_action',
                   side_effect=AssertionError), device_only() as launches:
            actual = program.run(*args)
        assert len(launches) == (count + 128 * group - 1) // (128 * group)
        assert actual._fields == simulator.FIELDS
        for name, value in zip(simulator.FIELDS, actual, strict=True):
            simulator.check_field(name, value, expected, simulator.TETS, *args[-2:])
            if count > 1:
                np.testing.assert_array_equal(value[[0, 3, 4]], 0)
        assert actual.nodal_force[-1, 2, 1] != 0
        if previous is not None:
            assert not np.array_equal(previous, actual.action[-1])
        previous = actual.action[-1]


test_unit_stretch = on_chip(simulator.test_unit_stretch)
test_node_masks_and_material_rebinding = on_chip(simulator.test_node_masks_and_material_rebinding)
