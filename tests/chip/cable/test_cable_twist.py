"""``cable_twist`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_twist.py, with every launch
sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_twist as simulator
from tests.cable.core.test_cable_twist import advance, dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_signed_twist = only(on_trainium(simulator.test_signed_twist), 'advance', 'level1')
test_pure_bending = only(on_trainium(simulator.test_pure_bending), 'advance', 'level1')
test_shared_edges = only(on_trainium(simulator.test_shared_edges), 'advance', 'level1')
test_degenerate = only(on_trainium(simulator.test_degenerate), 'advance', 'level1')
test_reactions = only(on_trainium(simulator.test_reactions), 'advance', 'level1')
test_carry = only(on_trainium(simulator.test_carry), 'advance', 'level1')
test_isolated_spin = only(on_trainium(simulator.test_isolated_spin), 'advance', 'level1')
test_nonfinite_isolation = only(on_trainium(simulator.test_nonfinite_isolation), 'advance', 'level1')
