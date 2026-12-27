"""fem_creep_consistent on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_creep_consistent as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

advance = chip_fixture(simulator.advance, 'nki')

test_seed61 = on_chip(simulator.test_seed61)
test_off_diagonal = on_chip(simulator.test_off_diagonal)
test_material = on_chip(simulator.test_material)
test_history_commit = on_chip(simulator.test_history_commit)
test_dynamic_constraints = on_chip(simulator.test_dynamic_constraints)
