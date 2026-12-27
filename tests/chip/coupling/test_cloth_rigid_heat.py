"""cloth_rigid_heat on a NeuronCore: the simulator cases of test_cloth_rigid_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.cloth_rigid import test_cloth_rigid_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

execute = device_fixture(cases.execute, cases)

test_kernel_two_sides_on_trainium = device_variant(cases.test_kernel_two_sides, cases)
test_held_with_small_capacity_on_trainium = device_variant(cases.test_held_with_small_capacity, cases)
test_exchange_on_trainium = device_variant(cases.test_exchange, cases)
test_environments_on_trainium = device_variant(cases.test_environments, cases)
test_release_and_rebind_on_trainium = device_variant(cases.test_release_and_rebind, cases)
