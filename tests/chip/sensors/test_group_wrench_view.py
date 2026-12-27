"""group_wrench_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_group_wrench_view import (  # noqa: F401
    run, test_couple_and_cancel, test_empty_group_ignores_origin, test_no_sources, test_only_tail_active,
    test_point_transport, test_runtime_changes,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]
