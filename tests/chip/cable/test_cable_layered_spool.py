"""``cable_layered_spool`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_layered_spool.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_layered_spool as simulator
from tests.cable.supports.test_cable_layered_spool import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_history = on_trainium(simulator.test_history)
