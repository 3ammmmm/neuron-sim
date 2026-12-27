"""mpm_fem_surface_heat on a NeuronCore: the simulator cases of test_mpm_fem_surface_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_mpm_fem_surface_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

advance = device_fixture(cases.advance, cases)

test_shared_reduction_on_trainium = device_variant(cases.test_shared_reduction, cases)
test_deformed_second_step_on_trainium = device_variant(cases.test_deformed_second_step, cases)
test_no_exchange_on_trainium = device_variant(cases.test_no_exchange, cases)
test_fixed_and_zero_weight_on_trainium = device_variant(cases.test_fixed_and_zero_weight, cases)
test_curve_crossing_on_trainium = device_variant(cases.test_curve_crossing, cases)
test_kernel_empty_mapping_on_trainium = device_variant(cases.test_kernel_empty_mapping, cases)
test_runtime_topology_on_trainium = device_variant(cases.test_runtime_topology, cases)
test_tail_isolation_on_trainium = device_variant(cases.test_tail_isolation, cases)
