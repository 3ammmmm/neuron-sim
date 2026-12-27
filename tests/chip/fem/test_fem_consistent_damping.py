"""fem_consistent_damping on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_consistent_damping as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_damping = on_chip(simulator.test_damping, level='nki')
test_nki_isolated_free_node = on_chip(simulator.test_nki_isolated_free_node)
