"""fem_open_interface_heat on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_open_interface_heat as simulator
from tests.support.chip_mirror import on_chip

pytestmark = pytest.mark.chip

test_full_exchange = on_chip(simulator.test_full_exchange, level='nki')
test_reuse_through_loss_and_reclosure = on_chip(simulator.test_reuse_through_loss_and_reclosure)
test_runtime_rebinding = on_chip(simulator.test_runtime_rebinding)
test_missing_mesh_and_empty_pairs = on_chip(simulator.test_missing_mesh_and_empty_pairs)
