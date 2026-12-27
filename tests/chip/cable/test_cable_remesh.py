"""``cable_remesh`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_remesh.py, with every launch
sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_remesh as simulator
from tests.cable.core.test_cable_remesh import advance, dtype, kernel  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_intervals = only(on_trainium(simulator.test_intervals), 'advance', 'nki')
test_sparse_atomic = only(on_trainium(simulator.test_sparse_atomic), 'advance', 'nki')
test_tail_reuse = only(on_trainium(simulator.test_tail_reuse), 'advance', 'nki')
test_switch_last_environment = only(on_trainium(simulator.test_switch_last_environment), 'advance', 'nki')
test_wrong_fraction = only(on_trainium(simulator.test_wrong_fraction), 'advance', 'nki')
