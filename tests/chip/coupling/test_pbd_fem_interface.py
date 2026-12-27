"""pbd_fem_interface on a NeuronCore: the simulator cases of test_pbd_fem_interface.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_pbd_fem_interface as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

test_projection_on_trainium = device_variant(cases.test_projection, cases, level='nki')
test_nki_public_entry_on_trainium = device_variant(cases.test_nki_public_entry, cases)
