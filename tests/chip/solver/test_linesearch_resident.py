"""linesearch_resident on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.linesearch import test_linesearch_resident as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_nested_plan': 'builds the nested resident plan only; launches nothing',
})
