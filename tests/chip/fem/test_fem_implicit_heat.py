"""fem_implicit_heat on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_implicit_heat as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_heat = on_chip(simulator.test_heat, level='nki')
test_nki_empty_nodes = on_chip(simulator.test_nki_empty_nodes, launch=False)
