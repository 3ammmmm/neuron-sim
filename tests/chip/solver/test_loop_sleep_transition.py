"""loop_sleep_transition on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.sleep import test_loop_sleep_transition as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_invalid_input': 'the inputs are refused before any launch',
})
