"""sph_pbd_heat on a NeuronCore: the simulator cases of test_sph_pbd_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_pbd_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

advance = device_fixture(cases.advance, cases)

test_kernel_moving_support_on_trainium = device_variant(cases.test_kernel_moving_support, cases)
test_single_equilibrium_on_trainium = device_variant(cases.test_single_equilibrium, cases)
test_shared_budget_and_reservoirs_on_trainium = device_variant(cases.test_shared_budget_and_reservoirs, cases)
test_kernel_inactive_on_trainium = device_variant(cases.test_kernel_inactive, cases)
test_batch_tail_on_trainium = device_variant(cases.test_batch_tail, cases)
