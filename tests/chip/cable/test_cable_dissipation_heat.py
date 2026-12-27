"""``cable_dissipation_heat`` on a NeuronCore: the simulator cases of
tests/cable/thermal/test_cable_dissipation_heat.py, with every launch sent to the device by
tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.thermal import test_cable_dissipation_heat as simulator
from tests.cable.thermal.test_cable_dissipation_heat import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_step = on_trainium(simulator.test_step)
