"""view_frame_handover on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_view_frame_handover import (  # noqa: F401
    run, test_history,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]
