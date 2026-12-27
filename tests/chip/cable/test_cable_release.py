"""``cable_release`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_release.py, with every
launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_release as simulator
from tests.cable.supports.test_cable_release import dtype, launch  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_short_overload = only(on_trainium(simulator.test_short_overload), 'launch', 'nki')
test_release_reconnect = only(on_trainium(simulator.test_release_reconnect), 'launch', 'nki')
test_stale_support = only(on_trainium(simulator.test_stale_support), 'launch', 'nki')
test_shared_tail = only(on_trainium(simulator.test_shared_tail), 'launch', 'nki')
test_disabled_and_reconnect = only(on_trainium(simulator.test_disabled_and_reconnect), 'launch', 'nki')
test_kernel_net_tension = only(on_trainium(simulator.test_kernel_net_tension), 'launch', 'nki')
test_oblique_and_coincident = only(on_trainium(simulator.test_oblique_and_coincident), 'launch', 'nki')
test_isolated_nodes = only(on_trainium(simulator.test_isolated_nodes), 'launch', 'nki')
