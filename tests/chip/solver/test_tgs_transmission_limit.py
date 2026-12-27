"""tgs_transmission_limit on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.tgs import test_tgs_transmission_limit as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_empty_axes[0-2-1]': 'no environments: nothing is launched, in the simulator either',
})
