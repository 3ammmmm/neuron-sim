"""``cable_guide`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_guide.py, with every
launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_guide as simulator
from tests.cable.supports.test_cable_guide import dtype, execute  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_kernel_shared_support = only(on_trainium(simulator.test_kernel_shared_support), 'execute', 'nki')
test_bend = only(on_trainium(simulator.test_bend), 'execute', 'nki')
test_moving_guide = only(on_trainium(simulator.test_moving_guide), 'execute', 'nki')
test_invalid_slots = only(on_trainium(simulator.test_invalid_slots), 'execute', 'nki')
