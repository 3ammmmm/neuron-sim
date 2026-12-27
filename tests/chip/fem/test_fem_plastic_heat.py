"""fem_plastic_heat on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_plastic_heat as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_nki = on_chip(simulator.test_nki)
