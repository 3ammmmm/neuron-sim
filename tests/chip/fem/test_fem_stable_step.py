"""fem_stable_step on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.core import test_fem_stable_step as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

run = chip_fixture(simulator.run, 'nki')

test_budget_edges = on_chip(simulator.test_budget_edges)
test_rounded_capacity = on_chip(simulator.test_rounded_capacity)
test_exact_integer_limit = on_chip(simulator.test_exact_integer_limit)
test_runtime_switch = on_chip(simulator.test_runtime_switch)
test_winding_and_faces = on_chip(simulator.test_winding_and_faces)
test_degenerate_isolation = on_chip(simulator.test_degenerate_isolation)
test_material_isolation = on_chip(simulator.test_material_isolation)
test_random_shared_nodes = on_chip(simulator.test_random_shared_nodes)
test_kernel_empty_mesh = on_chip(simulator.test_kernel_empty_mesh)
test_kernel_regular_tetrahedron = on_chip(simulator.test_kernel_regular_tetrahedron)
