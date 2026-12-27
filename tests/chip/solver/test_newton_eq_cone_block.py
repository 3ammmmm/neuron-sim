"""newton_eq_cone_block on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.newton import test_newton_eq_cone_block as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_caller_owns_block': "emits into a caller's context; launches nothing",
})
