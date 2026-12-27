"""rigid_fem_cable_joint on a NeuronCore: the simulator cases of test_rigid_fem_cable_joint.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_rigid_fem_cable_joint as cases
from tests.support.chip_launch import device_variant

pytestmark = pytest.mark.chip

programs = cases.programs

test_joint_on_trainium = device_variant(cases.test_joint, cases, level='nki')
