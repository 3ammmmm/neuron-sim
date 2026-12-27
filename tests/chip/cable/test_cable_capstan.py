"""``cable_capstan`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_capstan.py, with every
launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_capstan as simulator
from tests.cable.supports.test_cable_capstan import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_capstan = on_trainium(simulator.test_capstan)
test_nki_material_exhaustion = on_trainium(simulator.test_nki_material_exhaustion)
