"""view_dwell_events on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``runner`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_view_dwell_events import (  # noqa: F401
    runner, test_kernel_trace, test_partial_reset, test_reconfigure, test_tail_edges,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('runner', ['nki'], indirect=True, ids=['chip'])]
