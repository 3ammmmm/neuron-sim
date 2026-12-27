"""observation_time_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``execute`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_time_view import (  # noqa: F401
    execute, test_channel_clocks, test_generation_switch, test_mixed_batches, test_nonfinite_and_missing,
    test_runtime_policy, test_runtime_wrap, test_strict_expiry,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('execute', ['nki'], indirect=True, ids=['chip'])]
