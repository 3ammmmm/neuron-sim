"""relative_body_view on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``evaluate`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_relative_body_view import (  # noqa: F401
    evaluate, test_homogeneous_transform, test_mixed, test_moving_frame, test_permutation, test_rebind,
    test_selection, test_unselected_nan,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('evaluate', ['nki'], indirect=True, ids=['chip'])]
