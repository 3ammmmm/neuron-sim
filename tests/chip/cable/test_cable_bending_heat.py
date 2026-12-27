"""``cable_bending_heat`` on a NeuronCore: the simulator cases of tests/cable/thermal/test_cable_bending_heat.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.thermal import test_cable_bending_heat as simulator
from tests.cable.thermal.test_cable_bending_heat import corner, dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_nki_broadcast_support = on_trainium(simulator.test_nki_broadcast_support)
test_nki = on_trainium(simulator.test_nki)
