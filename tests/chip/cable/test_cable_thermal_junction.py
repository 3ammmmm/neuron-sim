"""``cable_thermal_junction`` on a NeuronCore: the simulator cases of
tests/cable/thermal/test_cable_thermal_junction.py, with every launch sent to the device by
tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.thermal import test_cable_thermal_junction as simulator
from tests.cable.thermal.test_cable_thermal_junction import dtype, execute  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_single_branch_broadcast = only(on_trainium(simulator.test_single_branch_broadcast), 'execute', 'nki')
test_exchange = only(on_trainium(simulator.test_exchange), 'execute', 'nki')
