"""``cable_reel_handoff`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_reel_handoff.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_reel_handoff as simulator
from tests.cable.supports.test_cable_reel_handoff import dtype, launch  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_both_ends = only(on_trainium(simulator.test_both_ends), 'launch', 'nki')
test_kernel_sweep = only(on_trainium(simulator.test_kernel_sweep), 'launch', 'nki')
test_threshold = only(on_trainium(simulator.test_threshold), 'launch', 'nki')
test_zero_step = only(on_trainium(simulator.test_zero_step), 'launch', 'nki')
test_history = only(on_trainium(simulator.test_history), 'launch', 'nki')
test_nki_fault = on_trainium(simulator.test_nki_fault)
