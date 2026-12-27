"""fem_thermal_clock on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_thermal_clock as simulator
from tests.support.chip_mirror import chip_fixture, on_chip

pytestmark = pytest.mark.chip

execute = chip_fixture(simulator.execute, 'nki')

test_schedule = on_chip(simulator.test_schedule)
test_kernel_checkpoint = on_chip(simulator.test_kernel_checkpoint)
test_period_switch = on_chip(simulator.test_period_switch)
test_kernel_async_batch = on_chip(simulator.test_kernel_async_batch)
test_accelerated_tie = on_chip(simulator.test_accelerated_tie)
test_elastic_damping = on_chip(simulator.test_elastic_damping)
test_absolute_deadline = on_chip(simulator.test_absolute_deadline)
test_insulated_inventory = on_chip(simulator.test_insulated_inventory)
test_collapsed_surface = on_chip(simulator.test_collapsed_surface)
test_shared_nodes = on_chip(simulator.test_shared_nodes)
test_free_nodes = on_chip(simulator.test_free_nodes)
test_nki_event_capacity = on_chip(simulator.test_nki_event_capacity)
test_nki_stalled_clock = on_chip(simulator.test_nki_stalled_clock)
