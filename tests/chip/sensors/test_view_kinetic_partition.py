"""view_kinetic_partition on a NeuronCore: the simulator tests, each kernel launch on the device.

The simulator tests' ``run`` fixture runs with its ``nki`` branch, whose launches ``on_chip`` sends
to the device.
"""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.observation.test_view_kinetic_partition import (  # noqa: F401
    run, test_coincident_internal_and_exclusions, test_cutoff_tail, test_inertia_scale, test_kernel_minimum_norm,
    test_overlapping_sets, test_reuse_runtime_inputs, test_rigid,
)

pytestmark = [pytest.mark.chip, pytest.mark.parametrize('run', ['nki'], indirect=True, ids=['chip'])]
