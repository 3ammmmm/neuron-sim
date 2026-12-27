"""sensor_drift_process on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_sensor_drift_process import (  # noqa: F401
    run, test_async_recovery, test_nonfinite_observations, test_opposite_innovations, test_reset_at_zero_time,
    test_reset_then_freeze, test_runtime_coefficients, test_short_long_and_zero, test_tail_permutation,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]
