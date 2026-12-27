"""fem_surface_convection on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_surface_convection as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_convection = on_chip(simulator.test_convection, level='nki')
