"""``cable_end_buffer`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_end_buffer.py, with
every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_end_buffer as simulator
from tests.cable.supports.test_cable_end_buffer import dtype, step  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_hit_hold_release_rebound = only(on_trainium(simulator.test_hit_hold_release_rebound), 'step', 'nki')
test_oblique_pairs = only(on_trainium(simulator.test_oblique_pairs), 'step', 'nki')
test_slack_and_lateral_reaction = only(on_trainium(simulator.test_slack_and_lateral_reaction), 'step', 'nki')
test_exact_tail_and_inward = only(on_trainium(simulator.test_exact_tail_and_inward), 'step', 'nki')
test_rebind_last_environment = only(on_trainium(simulator.test_rebind_last_environment), 'step', 'nki')
