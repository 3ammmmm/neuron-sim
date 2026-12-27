"""fem_rotating_frame on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.loads import test_fem_rotating_frame as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

run = chip_fixture(simulator.run, 'nki')

test_two_states = on_chip(simulator.test_two_states)
test_analytic = on_chip(simulator.test_analytic)
test_tail_isolation = on_chip(simulator.test_tail_isolation)
test_inactive = on_chip(simulator.test_inactive)
