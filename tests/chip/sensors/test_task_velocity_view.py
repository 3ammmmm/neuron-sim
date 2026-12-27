"""task_velocity_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_task_velocity_view import (  # noqa: F401
    run, test_dynamic_columns, test_empty_axes, test_hold_then_recover, test_isolation, test_many_batches,
    test_overflow, test_overlap_cancellation, test_shuffled_tail, test_uncovered_small_term,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]
