"""fem_heat_transfer on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_heat_transfer as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

run = chip_fixture(simulator.run, 'nki')

test_unit = on_chip(simulator.test_unit)
test_mixed_materials = on_chip(simulator.test_mixed_materials)
test_topology = on_chip(simulator.test_topology)
test_frames = on_chip(simulator.test_frames)
