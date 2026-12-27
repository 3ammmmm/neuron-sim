"""``cable_network`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_network.py, with every
launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_network as simulator
from tests.cable.core.test_cable_network import backend, dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_network = only(on_trainium(simulator.test_network), 'backend', 'nki')
