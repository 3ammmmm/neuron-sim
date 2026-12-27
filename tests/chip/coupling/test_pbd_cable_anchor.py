"""pbd_cable_anchor on a NeuronCore: the simulator cases of test_pbd_cable_anchor.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_pbd_cable_anchor as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

check = device_fixture(cases.check, cases)

test_kernel_shared_sweeps_on_trainium = device_variant(cases.test_kernel_shared_sweeps, cases)
test_dynamic_tail_on_trainium = device_variant(cases.test_dynamic_tail, cases)
test_fixed_on_trainium = device_variant(cases.test_fixed, cases)
test_address_on_trainium = device_variant(cases.test_address, cases)
test_kernel_history_expiry_on_trainium = device_variant(cases.test_kernel_history_expiry, cases)
test_invalid_padding_on_trainium = device_variant(cases.test_invalid_padding, cases)
test_kernel_empty_on_trainium = device_variant(cases.test_kernel_empty, cases)
