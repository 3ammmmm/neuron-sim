"""``cable_axial_force`` on a NeuronCore: the simulator cases with their launches sent to the device.

The masked case with lengths 5 and 3-4-5 holds the simulator to the closed form exactly; on the chip the
length comes from the hardware square root, 2 ulp short of 5 (6 - 1.4e-6 and 8 - 1.9e-6 in the force,
measured), so the device run of that case is held to the kernel tolerance of the rotation cases.
"""

import numpy as np
import pytest

from tests.cable.core import test_cable_axial_force as simulator
from tests.support.chip_replay_cable import on_trainium, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_diagonal_response = on_trainium(simulator.test_diagonal_response)
test_axial_relaxed_and_stretched = on_trainium(simulator.test_axial_relaxed_and_stretched)
test_kernel_rotations = on_trainium(simulator.test_kernel_rotations)
test_adjacent_edges_and_tail = on_trainium(simulator.test_adjacent_edges_and_tail)


@on_trainium
def test_masked_nonfinite_and_multiple_edge_axes():
    from neuron_sim.cable.core.cable_axial_force import kernel as cable

    end = np.array([[[[np.inf, np.nan, 0], [3, 4, 0]], [[0, 0, 0], [0, 0, -5]]]], np.float32)
    inputs = np.zeros_like(end), end, 3, 5, np.array([[False, True], [True, True]])
    force = np.array([[[[0, 0, 0], [6, 8, 0]], [[0, 0, 0], [0, 0, -10]]]], np.float32)
    result = cable.run(*inputs)
    numpy_ref = simulator.reference(*inputs)
    for actual, closed, ref, rule in zip(result[:3], (force, -force, np.array([[[0, 2], [-3, 2]]], np.float32)),
                                         numpy_ref[:3], (simulator.FORCE, simulator.FORCE, simulator.LENGTH), strict=True):
        simulator.kernel_check_scaled(actual, closed, rule)
        simulator.kernel_check_scaled(actual, ref, rule)
    np.testing.assert_array_equal(result.edge_valid, [[[False, True], [False, True]]], strict=True)
    np.testing.assert_array_equal(result.force_end, -result.force_start, strict=True)
