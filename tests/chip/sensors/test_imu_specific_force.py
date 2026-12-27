"""imu_specific_force on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``check`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.models.test_imu_specific_force import (  # noqa: F401
    check, test_bad_slots, test_dynamic_frames_and_selection, test_free_fall, test_inactive_poison,
    test_multiple_offsets, test_runtime_reassignment,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('check', ['nki'], indirect=True, ids=['chip'])]


def test_nki_public_view(check):  # noqa: F811
    """The public entry over every environment and sensor, against the reference exactly; ``check`` only carries the
    module's parametrization. The empty selections of the simulator test launch nothing and stay there."""
    from tests.sensors.models import test_imu_specific_force as cases
    cases.test_nki_public_view({})
