"""``cable_shear`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_shear.py, with every launch
sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_shear as simulator
from tests.cable.core.test_cable_shear import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_response = on_trainium(simulator.test_response)
