"""newton_friction_next_direction on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.newton_directions import test_newton_friction_next_direction as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_capacity': 'capacity check of the built kernel; launches nothing',
})
