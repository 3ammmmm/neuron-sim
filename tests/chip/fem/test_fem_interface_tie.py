"""fem_interface_tie on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.core import test_fem_interface_tie as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

execute = chip_fixture(simulator.execute, 'nki')

test_interface = on_chip(simulator.test_interface)
test_wrong_side_reduction = on_chip(simulator.test_wrong_side_reduction)
