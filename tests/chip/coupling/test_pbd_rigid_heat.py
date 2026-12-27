"""pbd_rigid_heat on a NeuronCore: the simulator cases of test_pbd_rigid_heat.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.pbd_rigid import test_pbd_rigid_heat as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

kernel = cases.kernel

test_nki_on_trainium = device_variant(cases.test_nki, cases)
test_nki_batch_entry_on_trainium = device_variant(cases.test_nki_batch_entry, cases, values={'links': [1]})
