"""fem_mixed_pressure on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_mixed_pressure as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

backend = chip_fixture(simulator.backend, 'nki')

test_assembly = on_chip(simulator.test_assembly)
test_reuse = on_chip(simulator.test_reuse)
