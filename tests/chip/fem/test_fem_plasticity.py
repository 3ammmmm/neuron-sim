"""fem_plasticity on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_plasticity as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

program = chip_fixture(simulator.program, 'nki')
frames = chip_fixture(simulator.frames, launch=True)

test_loading = on_chip(simulator.test_loading, launch=None)
test_random_assembly = on_chip(simulator.test_random_assembly)
test_kernel_masked_history = on_chip(simulator.test_kernel_masked_history)
