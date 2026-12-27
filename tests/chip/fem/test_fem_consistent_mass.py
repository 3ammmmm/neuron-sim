"""fem_consistent_mass on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.core import test_fem_consistent_mass as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

check = chip_fixture(simulator.check, 'nki')

test_off_diagonal = on_chip(simulator.test_off_diagonal)
test_shared = on_chip(simulator.test_shared)
test_reversed_translation = on_chip(simulator.test_reversed_translation)
test_masked_density = on_chip(simulator.test_masked_density)
test_zero_motion = on_chip(simulator.test_zero_motion)
test_dynamic_density = on_chip(simulator.test_dynamic_density)
