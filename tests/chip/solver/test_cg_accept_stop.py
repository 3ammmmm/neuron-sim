"""cg_accept_stop on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.cg import test_cg_accept_stop as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_capacity_and_compilation': 'compile and capacity checks; launches nothing',
})
