"""pgs_coupled_sweep on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.pgs import test_pgs_coupled_sweep as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_kernel_invalid_schedule': 'build refuses the schedule before any launch',
})
