"""fem_prescribed_motion on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.loads import test_fem_prescribed_motion as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

execute = chip_fixture(simulator.execute, 'nki')

test_mixed_axes = on_chip(simulator.test_mixed_axes)
test_steady_speed = on_chip(simulator.test_steady_speed)
test_shared_couple = on_chip(simulator.test_shared_couple)
test_release_rebind = on_chip(simulator.test_release_rebind)
test_fractional_step = on_chip(simulator.test_fractional_step)
test_id_only_change = on_chip(simulator.test_id_only_change)
test_nki_no_supports = on_chip(simulator.test_nki_no_supports)
