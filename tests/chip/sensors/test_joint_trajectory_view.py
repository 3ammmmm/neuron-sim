"""joint_trajectory_view on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_joint_trajectory_view import test_nki, test_nki_interface  # noqa: F401

pytestmark = pytest.mark.chip
