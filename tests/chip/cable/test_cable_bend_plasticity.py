"""``cable_bend_plasticity`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_bend_plasticity.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_bend_plasticity as simulator
from tests.cable.core.test_cable_bend_plasticity import dtype, launch  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_kernel_load_unload_reverse = only(on_trainium(simulator.test_kernel_load_unload_reverse), 'launch', 'nki')
test_shared_rotated = only(on_trainium(simulator.test_shared_rotated), 'launch', 'nki')
test_invalid = only(on_trainium(simulator.test_invalid), 'launch', 'nki')
test_kernel_perfect_plasticity = only(on_trainium(simulator.test_kernel_perfect_plasticity), 'launch', 'nki')
test_twisted = only(on_trainium(simulator.test_twisted), 'launch', 'nki')
test_threshold = only(on_trainium(simulator.test_threshold), 'launch', 'nki')
test_disconnected = only(on_trainium(simulator.test_disconnected), 'launch', 'nki')
test_interrupted_chain = only(on_trainium(simulator.test_interrupted_chain), 'launch', 'nki')
