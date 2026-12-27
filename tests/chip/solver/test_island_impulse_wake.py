"""island_impulse_wake on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.sleep import test_island_impulse_wake as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_nki_bad_endpoint': 'the endpoint is refused before any launch',
})
