"""fem_damping_heat on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_damping_heat as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_frame = on_chip(simulator.test_frame, level='nki')
test_frame_takes_lumped_capacity = on_chip(simulator.test_frame_takes_lumped_capacity)
