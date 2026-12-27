"""observation_window on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``evaluate`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_window import (  # noqa: F401
    evaluate, test_clipping, test_disconnected, test_dynamic, test_partial, test_weighted_ramp,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('evaluate', ['nki'], indirect=True, ids=['chip'])]
