"""``cable_material_transport`` on a NeuronCore: the simulator cases of
tests/cable/core/test_cable_material_transport.py, with every launch sent to the device by
tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_material_transport as simulator
from tests.cable.core.test_cable_material_transport import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_transport = on_trainium(simulator.test_transport)
test_nki_detect_bad_commit = on_trainium(simulator.test_nki_detect_bad_commit)
