"""joint_load_envelope on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``execute`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_joint_load_envelope import (  # noqa: F401
    execute, test_disabled_and_invalid_axes, test_handoff_and_independent_maxima, test_kernel_no_axes,
    test_local_reset_and_frozen_rows, test_reversal_and_first_peak, test_tail_runtime_inputs,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('execute', ['nki'], indirect=True, ids=['chip'])]
