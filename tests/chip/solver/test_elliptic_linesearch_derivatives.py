"""elliptic_linesearch_derivatives on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.newton import test_elliptic_linesearch_derivatives as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_compile_and_capacity': 'compile and capacity checks; launches nothing',
})
