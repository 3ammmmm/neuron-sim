"""view_joint_margins on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``level`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_view_joint_margins import (  # noqa: F401
    level, mixed_model, test_margins,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('level', ['nki'], indirect=True, ids=['chip'])]
