"""mpm_rigid_coupling on a NeuronCore: the simulator cases of test_mpm_rigid_coupling.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.mpm_rigid import test_mpm_rigid_coupling as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

kernel = cases.kernel

test_simulated_on_trainium = device_variant(cases.test_simulated, cases)
