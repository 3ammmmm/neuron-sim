"""cloth_cable_eyelet on a NeuronCore: the simulator cases of test_cloth_cable_eyelet.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_cloth_cable_eyelet as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

launch = device_fixture(cases.launch, cases)

test_crossing_rejects_old_segment_on_trainium = device_variant(cases.test_crossing_rejects_old_segment, cases)
test_stops_knots_and_endpoints_on_trainium = device_variant(cases.test_stops_knots_and_endpoints, cases)
test_reverse_across_three_edges_on_trainium = device_variant(cases.test_reverse_across_three_edges, cases)
test_slack_collapsed_and_disabled_spring_on_trainium = device_variant(cases.test_slack_collapsed_and_disabled_spring,
                                                                      cases)
test_shared_nodes_moving_history_on_trainium = device_variant(cases.test_shared_nodes_moving_history, cases)
test_two_rings_one_edge_on_trainium = device_variant(cases.test_two_rings_one_edge, cases)
test_deactivated_slots_clear_and_bridge_on_trainium = device_variant(cases.test_deactivated_slots_clear_and_bridge,
                                                                     cases)
test_empty_path_on_trainium = device_variant(cases.test_empty_path, cases)
