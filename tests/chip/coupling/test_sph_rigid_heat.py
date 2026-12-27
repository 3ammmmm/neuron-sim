"""sph_rigid_heat on a NeuronCore: the simulator cases of test_sph_rigid_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.sph_rigid import test_sph_rigid_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

launch = device_fixture(cases.launch, cases)

test_shared_limit_on_trainium = device_variant(cases.test_shared_limit, cases)
test_rotated_support_on_trainium = device_variant(cases.test_rotated_support, cases)
test_isothermal_on_trainium = device_variant(cases.test_isothermal, cases)
test_fixed_reverse_and_duplicates_on_trainium = device_variant(cases.test_fixed_reverse_and_duplicates, cases)
test_empty_on_trainium = device_variant(cases.test_empty, cases)
test_two_steps_on_trainium = device_variant(cases.test_two_steps, cases)
test_runtime_owner_on_trainium = device_variant(cases.test_runtime_owner, cases)
test_tail_isolated_on_trainium = device_variant(cases.test_tail_isolated, cases)
test_invalid_rows_on_trainium = device_variant(cases.test_invalid_rows, cases)
test_nki_array_port_on_trainium = device_variant(cases.test_nki_array_port, cases)
