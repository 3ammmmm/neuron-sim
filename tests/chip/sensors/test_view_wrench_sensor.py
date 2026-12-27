"""view_wrench_sensor on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``check`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_view_wrench_sensor import (  # noqa: F401
    check, test_cross_calibration, test_dynamic_bindings_and_poses, test_eccentric_transport, test_fault_isolation,
    test_range_switch_and_strict_endpoints, test_rotated_mount, test_shared_parameters,
    test_tail_and_reordered_environments, test_zero_force_couple,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('check', ['nki'], indirect=True, ids=['chip'])]
