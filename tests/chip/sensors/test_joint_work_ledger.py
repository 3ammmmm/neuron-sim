"""joint_work_ledger on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``level`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_joint_work_ledger import (  # noqa: F401
    level, test_batch, test_body_wrench, test_cancellation, test_invalid_reset_only, test_same_build_new_routing,
    test_switch_and_commit,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('level', ['nki'], indirect=True, ids=['chip'])]
