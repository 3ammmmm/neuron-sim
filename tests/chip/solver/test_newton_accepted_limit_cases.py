"""newton_accepted_limit on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.newton import test_newton_accepted_limit_cases as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_resident_ownership': "emits into a caller's context; launches nothing",
    'test_capacity': 'capacity check of the built kernel; launches nothing',
})
