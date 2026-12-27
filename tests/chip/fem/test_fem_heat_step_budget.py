"""fem_heat_step_budget on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_heat_step_budget as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

run = chip_fixture(simulator.run, 'nki')

test_shared_face = on_chip(simulator.test_shared_face)
test_signed_cancellation = on_chip(simulator.test_signed_cancellation)
test_inactive_nodes = on_chip(simulator.test_inactive_nodes)
test_insulated_and_degenerate = on_chip(simulator.test_insulated_and_degenerate)
test_prefix_budget = on_chip(simulator.test_prefix_budget)
test_large_budgets = on_chip(simulator.test_large_budgets)
test_rotated_tail = on_chip(simulator.test_rotated_tail)
test_empty_mesh = on_chip(simulator.test_empty_mesh)
test_runtime_material_and_capacity = on_chip(simulator.test_runtime_material_and_capacity)
