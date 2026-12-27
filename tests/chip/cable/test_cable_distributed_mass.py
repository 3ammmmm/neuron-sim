"""``cable_distributed_mass`` on a NeuronCore: the simulator cases of
tests/cable/core/test_cable_distributed_mass.py, with every launch sent to the device by
tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.core import test_cable_distributed_mass as simulator
from tests.cable.core.test_cable_distributed_mass import dtype, launch  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_frames = only(on_trainium(simulator.test_frames), 'launch', 'nki')
test_massless_loss = only(on_trainium(simulator.test_massless_loss), 'launch', 'nki')
test_nki_public_run = on_trainium(simulator.test_nki_public_run)
test_nki_rejects_wrong_endpoint = on_trainium(simulator.test_nki_rejects_wrong_endpoint)
