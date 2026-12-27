"""view_imu_preintegration on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_view_imu_preintegration import (  # noqa: F401
    run, test_constant, test_continuation_and_local_reset, test_dynamic_prefix_and_bias,
    test_invalid_prefix_survives_padding, test_noncommuting_order,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]
