"""drive_tracking_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``execute`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_drive_tracking_view import (  # noqa: F401
    execute, test_clock_validation, test_crossing_and_unconfirmed, test_dynamic_ids_and_local_reset, test_gap_interrupts_hold,
    test_pending_ties_and_same_sample, test_rewrite_in_gap, test_unsorted_rewrites,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('execute', ['nki'], indirect=True, ids=['chip'])]
