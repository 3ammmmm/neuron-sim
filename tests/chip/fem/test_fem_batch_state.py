"""fem_batch_state on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.core import test_fem_batch_state as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

advance = chip_fixture(simulator.advance, 'nki')
program = chip_fixture(simulator.program)

test_commit = on_chip(simulator.test_commit)
