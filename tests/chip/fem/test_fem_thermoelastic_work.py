"""fem_thermoelastic_work on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_thermoelastic_work as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_frame = on_chip(simulator.test_frame, level='nki')
test_reuse_raw_frame = on_chip(simulator.test_reuse_raw_frame)
test_empty_mesh = on_chip(simulator.test_empty_mesh, launch=False)
