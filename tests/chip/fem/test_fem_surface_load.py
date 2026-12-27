"""fem_surface_load on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.loads import test_fem_surface_load as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

check = chip_fixture(simulator.check, 'level1')

test_shared_nodes = on_chip(simulator.test_shared_nodes)
test_frames = on_chip(simulator.test_frames)
test_closed_form = on_chip(simulator.test_closed_form)
test_no_boundary = on_chip(simulator.test_no_boundary)
test_mixed_empty_and_coplanar = on_chip(simulator.test_mixed_empty_and_coplanar)
test_nonfinite_isolation = on_chip(simulator.test_nonfinite_isolation)
