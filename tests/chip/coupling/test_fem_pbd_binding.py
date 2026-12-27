"""fem_pbd_binding on a NeuronCore: the simulator cases of test_fem_pbd_binding.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_fem_pbd_binding as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

kernels = cases.kernels

test_projection_on_trainium = device_variant(cases.test_projection, cases, level='level1')
