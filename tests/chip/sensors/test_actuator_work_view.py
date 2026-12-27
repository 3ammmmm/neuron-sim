"""actuator_work_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``execute`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_actuator_work_view import (  # noqa: F401
    execute, test_dynamic_episodes, test_reverse_transmission, test_shared_joint, test_snapshot, test_static_layout,
    test_tail_isolation,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('execute', ['nki'], indirect=True, ids=['chip'])]
