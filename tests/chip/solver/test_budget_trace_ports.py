"""budget_trace_ports on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.linesearch import test_budget_trace_ports as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_invalid_mapping_rejected': 'the mapping is refused before any launch',
})
