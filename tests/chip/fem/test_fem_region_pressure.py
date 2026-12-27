"""fem_region_pressure on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_region_pressure as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

program = chip_fixture(simulator.program)

test_level1 = on_chip(simulator.test_level1)
test_level1_empty_mesh = on_chip(simulator.test_level1_empty_mesh, launch=False)
test_level1_degenerate_reference_and_broadcast = on_chip(simulator.test_level1_degenerate_reference_and_broadcast)
