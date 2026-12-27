"""mpm_cloth_exchange on a NeuronCore: the simulator cases of test_mpm_cloth_exchange.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.

Known failure on trn2 (2026-12-27), so the operator stays 'simulator': in the second frame of the 129-environment
feedback case, grid_velocity of environment 8 at grid node 62 (grid mass 8.4e-6) is 1.22 times the 16-eps bound
(0.049104690 against 0.049102247); every other case and field passes. The grid mass and momentum are bit-identical
to the simulator's; the exchange divides the impulse by that small mass, which magnifies sub-ulp differences of
the chip's rsqrt (correctly rounded within 0.8 ulp, the simulator's within 1.04 ulp) and of the kernel's
reciprocal-and-multiply against the reference's division. The simulator passes the same case at 0.94 of the bound,
and with one Newton step on its reciprocal and rsqrt it also lands on 1.22. NKI has no float division that would
match the reference.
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
