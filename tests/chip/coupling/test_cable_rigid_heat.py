"""cable_rigid_heat on a NeuronCore: the simulator cases of test_cable_rigid_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.cable_rigid import test_cable_rigid_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

execute = device_fixture(cases.execute, cases)

test_exchange_on_trainium = device_variant(cases.test_exchange, cases)
test_isolated_on_trainium = device_variant(cases.test_isolated, cases)
test_no_bodies_on_trainium = device_variant(cases.test_no_bodies, cases)
test_swap_on_trainium = device_variant(cases.test_swap, cases)
test_kernel_two_steps_on_trainium = device_variant(cases.test_kernel_two_steps, cases)
test_mixed_on_trainium = device_variant(cases.test_mixed, cases)
