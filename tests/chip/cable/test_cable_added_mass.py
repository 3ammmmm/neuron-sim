"""``cable_added_mass`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_added_mass.py, with every
launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_added_mass as simulator
from tests.cable.core.test_cable_added_mass import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_nki = on_trainium(simulator.test_nki)
test_nki_reuse = on_trainium(simulator.test_nki_reuse)
