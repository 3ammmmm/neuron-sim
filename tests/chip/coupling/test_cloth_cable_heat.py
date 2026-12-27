"""cloth_cable_heat on a NeuronCore: the simulator cases of test_cloth_cable_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_cloth_cable_heat as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

execute = device_fixture(cases.execute, cases)
kernel_single = cases.kernel_single

test_dynamic_frames_on_trainium = device_variant(cases.test_dynamic_frames, cases)
test_no_response_on_trainium = device_variant(cases.test_no_response, cases)
test_eight_on_one_edge_on_trainium = device_variant(cases.test_eight_on_one_edge, cases)
test_repeated_endpoints_on_trainium = device_variant(cases.test_repeated_endpoints, cases)
test_cancellation_on_trainium = device_variant(cases.test_cancellation, cases)
test_shared_nodes_on_trainium = device_variant(cases.test_shared_nodes, cases)
