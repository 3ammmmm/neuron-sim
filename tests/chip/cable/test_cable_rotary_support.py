"""``cable_rotary_support`` on a NeuronCore: the simulator cases of
tests/cable/supports/test_cable_rotary_support.py, with every launch sent to the device by
tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_rotary_support as simulator
from tests.cable.supports.test_cable_rotary_support import dtype, step  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_turn_and_reverse = only(on_trainium(simulator.test_turn_and_reverse), 'step', 'nki')
test_fold = only(on_trainium(simulator.test_fold), 'step', 'nki')
test_stops = only(on_trainium(simulator.test_stops), 'step', 'nki')
test_kernel_free_and_locked = only(on_trainium(simulator.test_kernel_free_and_locked), 'step', 'nki')
test_kernel_release_and_rebind = only(on_trainium(simulator.test_kernel_release_and_rebind), 'step', 'nki')
test_kernel_corotation = only(on_trainium(simulator.test_kernel_corotation), 'step', 'nki')
test_shared_fixed = only(on_trainium(simulator.test_shared_fixed), 'step', 'nki')
test_no_slots = only(on_trainium(simulator.test_no_slots), 'step', 'nki')
test_following_tail = only(on_trainium(simulator.test_following_tail), 'step', 'nki')
