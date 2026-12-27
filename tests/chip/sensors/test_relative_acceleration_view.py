"""relative_acceleration_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_relative_acceleration_view import (  # noqa: F401
    run, test_common_motion, test_coriolis, test_rebind, test_same_body, test_world,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]
