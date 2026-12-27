"""``cable_plastic_heat`` on a NeuronCore: the simulator cases of tests/cable/thermal/test_cable_plastic_heat.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.thermal import test_cable_plastic_heat as simulator
from tests.cable.thermal.test_cable_plastic_heat import dtype, execute  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_feedback = only(on_trainium(simulator.test_feedback), 'execute', 'nki')
test_reject_elastic_heat = only(on_trainium(simulator.test_reject_elastic_heat), 'execute', 'nki')
