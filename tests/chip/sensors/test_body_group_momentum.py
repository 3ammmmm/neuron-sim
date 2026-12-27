"""body_group_momentum on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``launch`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_body_group_momentum import (  # noqa: F401
    compiler, launch, test_change_membership, test_pure_orbit, test_random_frames_and_overlap,
    test_rigid_translation, test_rotated_single_spin,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('launch', ['nki'], indirect=True, ids=['chip'])]
