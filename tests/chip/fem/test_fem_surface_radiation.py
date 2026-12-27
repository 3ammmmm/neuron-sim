"""fem_surface_radiation on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_surface_radiation as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

launch = chip_fixture(simulator.launch, 'nki')

test_plane = on_chip(simulator.test_plane)
test_hot_vertex = on_chip(simulator.test_hot_vertex)
test_shared = on_chip(simulator.test_shared)
test_runtime_switch = on_chip(simulator.test_runtime_switch)
test_no_exterior = on_chip(simulator.test_no_exterior)
test_zero_step_and_insulation = on_chip(simulator.test_zero_step_and_insulation)
