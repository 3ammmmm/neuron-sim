"""``cable_mass_load`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_mass_load.py, with every
launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_mass_load as simulator
from tests.cable.core.test_cable_mass_load import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_mass_load = on_trainium(simulator.test_mass_load)
test_level1_run_defaults = on_trainium(simulator.test_level1_run_defaults)
