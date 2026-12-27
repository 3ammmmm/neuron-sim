"""newton_resident_plan on the NeuronCore: the simulator tests' inputs, reference and checks, every launch on the core."""

import pytest

from tests.solver.newton import test_newton_resident_plan as simulator
from tests.support import chip_replay_solver as chip_replay

pytestmark = pytest.mark.chip

chip_replay.replay_module(simulator, globals(), exclude={
    'test_stale_backedge': 'plan validation of a miswired program only; launches nothing',
    'test_invalid_configuration': 'the configuration is refused before any launch',
    'test_cone_ports_and_workspace': "checks the plan's ports and workspace; launches nothing",
})
