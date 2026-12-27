"""fem_relaxation_heat on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_relaxation_heat as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

launch = chip_fixture(simulator.launch, 'nki')

test_source = on_chip(simulator.test_source)
test_shared_nodes = on_chip(simulator.test_shared_nodes)
test_inactive_and_reset = on_chip(simulator.test_inactive_and_reset)
test_feedback = on_chip(simulator.test_feedback)
test_double_heat_detected = on_chip(simulator.test_double_heat_detected)
