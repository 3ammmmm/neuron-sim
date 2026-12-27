"""mpm_cloth_exchange on a NeuronCore: the simulator cases of test_mpm_cloth_exchange.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_mpm_cloth_exchange as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

level = device_fixture(cases.level, cases, scope='module')
frames = device_fixture(cases.frames, cases, param=None, scope='module',
                        params=[(1, 'center'), (7, 'mixed'), (129, 'feedback'), (7, 'empty'), (7, 'rectangular')])

test_exchange_on_trainium = device_variant(cases.test_exchange, cases, launched_in_setup=True)
test_balance_and_independent_trajectory_on_trainium = device_variant(cases.test_balance_and_independent_trajectory,
                                                                     cases, launched_in_setup=True)
test_masks_and_no_response_on_trainium = device_variant(cases.test_masks_and_no_response, cases, launched_in_setup=True)
