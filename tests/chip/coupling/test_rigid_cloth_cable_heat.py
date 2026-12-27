"""rigid_cloth_cable_heat on a NeuronCore: the simulator cases of test_rigid_cloth_cable_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_rigid_cloth_cable_heat as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

test_exchange_on_trainium = device_variant(cases.test_exchange, cases, level='nki')
test_nki_missing_branch_on_trainium = device_variant(cases.test_nki_missing_branch, cases)
