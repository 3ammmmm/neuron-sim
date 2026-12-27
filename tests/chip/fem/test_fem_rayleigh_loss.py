"""fem_rayleigh_loss on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_rayleigh_loss as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_rayleigh = on_chip(simulator.test_rayleigh, level='nki')
test_nki_grouped_broadcast = on_chip(simulator.test_nki_grouped_broadcast)
