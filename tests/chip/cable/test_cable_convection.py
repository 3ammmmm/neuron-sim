"""``cable_convection`` on a NeuronCore: the simulator cases of tests/cable/thermal/test_cable_convection.py, with
every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.thermal import test_cable_convection as simulator
from tests.cable.thermal.test_cable_convection import dtype, execute  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_uniform = only(on_trainium(simulator.test_uniform), 'execute', 'nki')
test_stretch = only(on_trainium(simulator.test_stretch), 'execute', 'nki')
test_junction = only(on_trainium(simulator.test_junction), 'execute', 'nki')
test_mixed_tail = only(on_trainium(simulator.test_mixed_tail), 'execute', 'nki')
