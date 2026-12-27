"""fem_fiber on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.material import test_fem_fiber as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_response = on_chip(simulator.test_response)
test_reuse = on_chip(simulator.test_reuse)
