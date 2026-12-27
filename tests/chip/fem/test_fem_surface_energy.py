"""fem_surface_energy on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.loads import test_fem_surface_energy as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_surface = on_chip(simulator.test_surface, level='nki')
test_nki_dynamic_tension = on_chip(simulator.test_nki_dynamic_tension)
