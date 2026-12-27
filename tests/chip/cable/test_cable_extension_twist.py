"""``cable_extension_twist`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_extension_twist.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_extension_twist as simulator
from tests.cable.core.test_cable_extension_twist import dtype, execute  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_gradient = only(on_trainium(simulator.test_gradient), 'execute', 'nki')
test_masks_and_wrap = only(on_trainium(simulator.test_masks_and_wrap), 'execute', 'nki')
test_rotating_junction = only(on_trainium(simulator.test_rotating_junction), 'execute', 'nki')
test_nki_public_run = on_trainium(simulator.test_nki_public_run)
