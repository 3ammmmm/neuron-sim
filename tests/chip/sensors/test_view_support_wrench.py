"""view_support_wrench on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``check`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_view_support_wrench import (  # noqa: F401
    check, test_bad_channels, test_couple_shear_empty, test_dynamic_planes, test_no_channels, test_nonzero_normal,
    test_offset, test_pure_torque, test_signed_support, test_tilted_plane, test_translation_invariance,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('check', ['nki'], indirect=True, ids=['chip'])]
