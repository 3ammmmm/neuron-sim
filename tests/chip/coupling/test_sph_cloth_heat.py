"""sph_cloth_heat on a NeuronCore: the simulator cases of test_sph_cloth_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_cloth_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

launch = device_fixture(cases.launch, cases)
kernel = cases.kernel
single_launch = device_fixture(cases.single_launch, cases)

test_shared_vertices_on_trainium = device_variant(cases.test_shared_vertices, cases)
test_mixed_reservoirs_on_trainium = device_variant(cases.test_mixed_reservoirs, cases)
test_all_prescribed_on_trainium = device_variant(cases.test_all_prescribed, cases)
test_degenerate_on_trainium = device_variant(cases.test_degenerate, cases)
test_invalid_and_disabled_on_trainium = device_variant(cases.test_invalid_and_disabled, cases)
test_dynamic_frames_on_trainium = device_variant(cases.test_dynamic_frames, cases)
test_support_boundary_on_trainium = device_variant(cases.test_support_boundary, cases)
test_tail_on_trainium = device_variant(cases.test_tail, cases)
test_nki_broadcast_on_trainium = device_variant(cases.test_nki_broadcast, cases)
test_isothermal_on_trainium = device_variant(cases.test_isothermal, cases)
test_single_shared_vertices_on_trainium = device_variant(cases.test_single_shared_vertices, cases)
test_reservoirs_on_trainium = device_variant(cases.test_reservoirs, cases)
test_inactive_and_bad_on_trainium = device_variant(cases.test_inactive_and_bad, cases)
test_moving_frames_on_trainium = device_variant(cases.test_moving_frames, cases)
test_single_tail_on_trainium = device_variant(cases.test_single_tail, cases)
test_nki_array_interface_on_trainium = device_variant(cases.test_nki_array_interface, cases)
test_nki_two_capacities_on_trainium = device_variant(cases.test_nki_two_capacities, cases)
