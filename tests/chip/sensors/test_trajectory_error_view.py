"""trajectory_error_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``advance`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_trajectory_error_view import (  # noqa: F401
    advance, test_common_rotation, test_dynamic_tail, test_interruption_reset_recovery, test_kernel_comoving_offset,
    test_shortest_arc, test_unequal_and_zero_time,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('advance', ['nki'], indirect=True, ids=['chip'])]
