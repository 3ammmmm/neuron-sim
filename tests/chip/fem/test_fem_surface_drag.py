"""fem_surface_drag on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.loads import test_fem_surface_drag as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_nki = on_chip(simulator.test_nki)
test_nki_broadcast = on_chip(simulator.test_nki_broadcast)
