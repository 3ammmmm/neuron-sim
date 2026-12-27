"""``cable_axial_damping`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_axial_damping.py, with
every launch sent to the device by tests/support/chip_replay_cable.py."""

import numpy as np
import pytest

from tests.cable.core import test_cable_axial_damping as simulator
from tests.cable.core.test_cable_axial_damping import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip
nenv = simulator.nenv

test_kernel_adjacent_edges = on_trainium(simulator.test_kernel_adjacent_edges)
test_kernel_spatial_dissipation = on_trainium(simulator.test_kernel_spatial_dissipation)
test_nonfinite_and_broadcast = on_trainium(simulator.test_nonfinite_and_broadcast)


def _within(actual, expected, rule):
    """The kernel rule of the tolerance table that the module's rotation cases use."""
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    assert (np.abs(actual - expected) / (np.abs(expected) + rule['floor'])).max() <= rule['kernel']


def _hand_edge(nenv, relative, damping, rate, force, power):
    """The simulator case holds forces, rates and power to the closed form exactly; on the chip the rate of a
    3-4-5 edge comes from the hardware square root and divide, 1 ulp off (6 - 4.8e-7 for 6 in the force,
    measured), so the device run is held to the kernel rules of the tolerance table (qfrc_damper,
    ten_velocity) that the module's other kernel cases use; masks stay exact."""
    from neuron_sim.cable.core.cable_axial_damping import kernel as cable

    start = np.tile(np.array([2, -1, 4], np.float32), (nenv, 1))
    end = start + np.array([3, 4, 0], np.float32)
    left = np.tile(np.array([1, 2, -3], np.float32), (nenv, 1))
    right = left + np.array(relative, np.float32)
    expected = np.tile(np.array(force, np.float32), (nenv, 1))
    for inputs, sign in (((start, end, left, right, damping, True), 1), ((end, start, right, left, damping, True), -1)):
        result = cable.run(*inputs)
        numpy_ref = simulator.reference(*inputs)
        for got, want, ref, rule in zip(result[:3], (sign * expected, -sign * expected, np.full(nenv, rate)),
                                        numpy_ref[:3], (simulator.FORCE, simulator.FORCE, simulator.RATE), strict=True):
            _within(got, want, rule)
            _within(got, ref, rule)
        np.testing.assert_array_equal(result.edge_valid, np.ones(nenv, bool), strict=True)
        np.testing.assert_array_equal(result.force_end, -result.force_start, strict=True)
        work = np.sum(inputs[2] * result.force_start + inputs[3] * result.force_end, axis=-1)
        _within(work, np.full(nenv, power), simulator.FORCE)


_hand_edge.pytestmark = simulator.test_kernel_hand_edge.pytestmark
test_kernel_hand_edge = on_trainium(_hand_edge)
