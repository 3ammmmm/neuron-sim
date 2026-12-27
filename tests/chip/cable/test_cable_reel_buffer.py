"""``cable_reel_buffer`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_reel_buffer.py, with
every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_reel_buffer as simulator
from tests.cable.supports.test_cable_reel_buffer import dtype, solve  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_joint_commit = only(on_trainium(simulator.test_joint_commit), 'solve', 'nki')
test_reuse_reverse_unload = only(on_trainium(simulator.test_reuse_reverse_unload), 'solve', 'nki')
test_fixed_span_and_locked_stops = only(on_trainium(simulator.test_fixed_span_and_locked_stops), 'solve', 'nki')
test_mixed_broadcast_and_tail = only(on_trainium(simulator.test_mixed_broadcast_and_tail), 'solve', 'nki')
test_nki_public_run = on_trainium(simulator.test_nki_public_run)
