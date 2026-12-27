"""fem_pressure_tangent on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.loads import test_fem_pressure_tangent as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

launch = chip_fixture(simulator.launch, 'nki')

test_rotation = on_chip(simulator.test_rotation)
test_scale_reversed_winding = on_chip(simulator.test_scale_reversed_winding)
test_kernel_pressure_only = on_chip(simulator.test_kernel_pressure_only)
test_degenerate_opening = on_chip(simulator.test_degenerate_opening)
test_kernel_shared_nodes = on_chip(simulator.test_kernel_shared_nodes)
test_reuse_and_padding = on_chip(simulator.test_reuse_and_padding)
test_empty_faces = on_chip(simulator.test_empty_faces, launch=False)
