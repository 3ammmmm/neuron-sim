"""fem_chamber_heat on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_chamber_heat as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_chamber = on_chip(simulator.test_chamber, level='nki')
test_switch = on_chip(simulator.test_switch, level='nki')
test_nki_negative_energy = on_chip(simulator.test_nki_negative_energy)
