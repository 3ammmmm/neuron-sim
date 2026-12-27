"""mpm_cable_heat on a NeuronCore: the simulator cases of test_mpm_cable_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_mpm_cable_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

run = device_fixture(cases.run, cases)

test_shared_endpoints_on_trainium = device_variant(cases.test_shared_endpoints, cases)
test_single_contact_energy_on_trainium = device_variant(cases.test_single_contact_energy, cases)
test_reversed_edge_and_distinct_widths_on_trainium = device_variant(cases.test_reversed_edge_and_distinct_widths, cases)
test_tail_and_moving_stencils_on_trainium = device_variant(cases.test_tail_and_moving_stencils, cases)
test_fractional_geometry_on_trainium = device_variant(cases.test_fractional_geometry, cases)
test_kernel_cross_cells_on_trainium = device_variant(cases.test_kernel_cross_cells, cases)
test_endpoint_exemptions_on_trainium = device_variant(cases.test_endpoint_exemptions, cases)
test_kernel_no_exchange_on_trainium = device_variant(cases.test_kernel_no_exchange, cases)
