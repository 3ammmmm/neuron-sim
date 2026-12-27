"""sensor_mount_randomization on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launch`` fixture runs with its ``level1`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_sensor_mount_randomization import (  # noqa: F401
    launch, test_dynamic_group_identity, test_endpoints, test_noncommuting, test_repeat_and_resample,
    test_restore_without_samples, test_shared_and_independent, test_tail_mixed_commit, test_zero_errors,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('launch', ['level1'], indirect=True, ids=['chip'])]
