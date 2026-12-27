"""observation_decimator on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launch`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_observation_decimator import (  # noqa: F401
    launch, test_stream,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('launch', ['nki'], indirect=True, ids=['chip'])]
