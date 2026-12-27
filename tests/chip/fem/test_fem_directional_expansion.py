"""fem_directional_expansion on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_directional_expansion as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_expansion = on_chip(simulator.test_expansion, level='nki')
