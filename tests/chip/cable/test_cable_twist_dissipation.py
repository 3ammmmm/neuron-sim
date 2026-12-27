"""``cable_twist_dissipation`` on a NeuronCore: the simulator cases of
tests/cable/core/test_cable_twist_dissipation.py, with every launch sent to the device by
tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_twist_dissipation as simulator
from tests.cable.core.test_cable_twist_dissipation import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_nki = on_trainium(simulator.test_nki)
test_nki_no_hinges = on_trainium(simulator.test_nki_no_hinges)
