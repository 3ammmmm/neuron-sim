"""fem_creep on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_creep as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

advance = chip_fixture(simulator.advance, 'nki')

test_creep = on_chip(simulator.test_creep)
test_lost_history = on_chip(simulator.test_lost_history)
