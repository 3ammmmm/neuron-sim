"""fem_viscoelastic on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_viscoelastic as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

advance = chip_fixture(simulator.advance, 'nki')

test_frame = on_chip(simulator.test_frame)
test_single_tet = on_chip(simulator.test_single_tet)
