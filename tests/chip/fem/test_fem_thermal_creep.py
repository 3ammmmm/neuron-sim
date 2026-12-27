"""fem_thermal_creep on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_thermal_creep as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

launch = chip_fixture(simulator.launch, 'nki')

test_frame = on_chip(simulator.test_frame)
test_load_unload = on_chip(simulator.test_load_unload)
