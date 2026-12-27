"""fem_thermal_strain on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_thermal_strain as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

program = chip_fixture(simulator.program, 'level1')

test_kernel_free_expansion = on_chip(simulator.test_kernel_free_expansion)
test_fixed_corner = on_chip(simulator.test_fixed_corner)
test_rebind = on_chip(simulator.test_rebind)
test_invalid_shared = on_chip(simulator.test_invalid_shared)
test_empty_mesh = on_chip(simulator.test_empty_mesh, launch=False)
