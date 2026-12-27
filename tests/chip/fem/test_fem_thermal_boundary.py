"""fem_thermal_boundary on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_thermal_boundary as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

execute = chip_fixture(simulator.execute, 'nki')

test_current_geometry = on_chip(simulator.test_current_geometry)
test_declared_subset = on_chip(simulator.test_declared_subset)
test_zero_capacity_signed_heat = on_chip(simulator.test_zero_capacity_signed_heat)
test_shared_commit_once = on_chip(simulator.test_shared_commit_once)
test_switch_and_collapse = on_chip(simulator.test_switch_and_collapse)
test_conduction_only_or_instant_commit = on_chip(simulator.test_conduction_only_or_instant_commit)
