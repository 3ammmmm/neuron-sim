"""sensor_clock_randomization on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``kernel`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_sensor_clock_randomization import (  # noqa: F401
    kernel, test_adjacent_endpoints, test_exact_sequence_carries, test_masked_redraw, test_multi_sample_switch,
    test_partial_batch_trajectory, test_ppm_and_negative_offset, test_rate_override_and_hold,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('kernel', ['nki'], indirect=True, ids=['chip'])]
