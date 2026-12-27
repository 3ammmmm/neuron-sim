"""``cable_drag`` on a NeuronCore: the simulator cases of tests/cable/core/test_cable_drag.py, with every launch sent
to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_drag as simulator
from tests.cable.core.test_cable_drag import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_drag = on_trainium(simulator.test_drag)
test_nki_public_entry = on_trainium(simulator.test_nki_public_entry)
test_nki_no_edges = on_trainium(simulator.test_nki_no_edges)
