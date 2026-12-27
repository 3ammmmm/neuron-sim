"""sph_fem_permeation on a NeuronCore: the simulator cases of test_sph_fem_permeation.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_sph_fem_permeation as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

level = device_fixture(cases.level, cases, scope='module')
mixed = device_fixture(cases.mixed, cases, param=None, scope='module')

test_exchange_on_trainium = device_variant(cases.test_exchange, cases, launched_in_setup=True)
test_reuse_and_recovery_on_trainium = device_variant(cases.test_reuse_and_recovery, cases)
test_rigid_tail_on_trainium = device_variant(cases.test_rigid_tail, cases)
test_single_particle_on_trainium = device_variant(cases.test_single_particle, cases)
test_shared_patch_on_trainium = device_variant(cases.test_shared_patch, cases)
