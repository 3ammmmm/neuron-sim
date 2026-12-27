"""fem_foundation on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.loads import test_fem_foundation as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

evaluate = chip_fixture(simulator.evaluate, 'nki')

test_shared_nodes = on_chip(simulator.test_shared_nodes)
test_release = on_chip(simulator.test_release)
test_empty_boundary = on_chip(simulator.test_empty_boundary)
test_one_point = on_chip(simulator.test_one_point)
test_new_frame = on_chip(simulator.test_new_frame)
