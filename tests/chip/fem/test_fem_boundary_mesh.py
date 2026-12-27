"""fem_boundary_mesh on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.core import test_fem_boundary_mesh as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_boundary = on_chip(simulator.test_boundary, level='level1')
test_raw_bindings = on_chip(simulator.test_raw_bindings, level='level1')
