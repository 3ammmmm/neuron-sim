"""``cable_frame_transport`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_frame_transport.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_frame_transport as simulator
from tests.cable.core.test_cable_frame_transport import dtype, execute, history  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_kernel_history = only(on_trainium(simulator.test_kernel_history, body=False), 'execute', 'nki')
test_batch_boundary = only(on_trainium(simulator.test_batch_boundary), 'execute', 'nki')
test_shuffled_chains = only(on_trainium(simulator.test_shuffled_chains), 'execute', 'nki')
test_independent_rotation = only(on_trainium(simulator.test_independent_rotation), 'execute', 'nki')
