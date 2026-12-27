"""``cable_thermal_strain`` on a NeuronCore: the simulator cases of tests/cable/thermal/test_cable_thermal_strain.py,
with every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.thermal import test_cable_thermal_strain as simulator
from tests.cable.thermal.test_cable_thermal_strain import backend, dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_axial = only(on_trainium(simulator.test_axial), 'backend', 'nki')
test_kernel_network = only(on_trainium(simulator.test_kernel_network), 'backend', 'nki')
