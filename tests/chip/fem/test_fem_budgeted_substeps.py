"""fem_budgeted_substeps on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.core import test_fem_budgeted_substeps as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

run = chip_fixture(simulator.run, 'nki')

test_translation = on_chip(simulator.test_translation)
test_blocked = on_chip(simulator.test_blocked)
test_adaptive = on_chip(simulator.test_adaptive)
test_kernel_resume = on_chip(simulator.test_kernel_resume)
