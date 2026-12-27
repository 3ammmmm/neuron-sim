"""``cable_dual_reel`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_dual_reel.py, with
every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_dual_reel as simulator
from tests.cable.supports.test_cable_dual_reel import solve  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_shared_budget = only(on_trainium(simulator.test_shared_budget), 'solve', 'nki')
test_release_and_reversal = only(on_trainium(simulator.test_release_and_reversal), 'solve', 'nki')
test_competing_batch = only(on_trainium(simulator.test_competing_batch), 'solve', 'nki')
test_kernel_moving_supports = only(on_trainium(simulator.test_kernel_moving_supports), 'solve', 'nki')
test_swap = only(on_trainium(simulator.test_swap), 'solve', 'nki')
test_fixed_and_slack = only(on_trainium(simulator.test_fixed_and_slack), 'solve', 'nki')
test_single_segment = only(on_trainium(simulator.test_single_segment), 'solve', 'nki')
