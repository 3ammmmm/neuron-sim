"""sph_cloth_body on a NeuronCore: the simulator cases of test_sph_cloth_body.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_cloth_body as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

launch = device_fixture(cases.launch, cases)

test_moving_eccentric_on_trainium = device_variant(cases.test_moving_eccentric, cases)
test_shared_edge_on_trainium = device_variant(cases.test_shared_edge, cases)
test_supports_on_trainium = device_variant(cases.test_supports, cases)
test_invalid_mass_and_padding_on_trainium = device_variant(cases.test_invalid_mass_and_padding, cases)
test_reuse_geometry_and_masks_on_trainium = device_variant(cases.test_reuse_geometry_and_masks, cases)
test_two_step_feedback_on_trainium = device_variant(cases.test_two_step_feedback, cases)
test_multiple_bodies_on_trainium = device_variant(cases.test_multiple_bodies, cases)
test_collapsed_and_outside_on_trainium = device_variant(cases.test_collapsed_and_outside, cases)
test_empty_exchange_on_trainium = device_variant(cases.test_empty_exchange, cases)
test_kernel_tail_isolation_on_trainium = device_variant(cases.test_kernel_tail_isolation, cases)
