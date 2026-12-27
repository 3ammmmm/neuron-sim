"""sph_pbd_exchange on a NeuronCore: the simulator cases of test_sph_pbd_exchange.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_pbd_exchange as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

run = device_fixture(cases.run, cases, param='level1')

test_exchange_on_trainium = device_variant(cases.test_exchange, cases)
