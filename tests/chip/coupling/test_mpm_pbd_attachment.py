"""mpm_pbd_attachment on a NeuronCore: the simulator cases of test_mpm_pbd_attachment.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

import pytest

from tests.coupling.deformable import test_mpm_pbd_attachment as cases
from tests.support.chip_launch import device_fixture, device_variant

pytestmark = pytest.mark.chip

launch = device_fixture(cases.launch, cases, scope='module')
frames = cases.frames

test_two_frames_on_trainium = device_variant(cases.test_two_frames, cases, launched_in_setup=True)
test_topology_on_trainium = device_variant(cases.test_topology, cases)
test_kernel_empty_particles_on_trainium = device_variant(cases.test_kernel_empty_particles, cases,
                                                        values={'envs': [7]})
test_rounded_displacement_on_trainium = device_variant(cases.test_rounded_displacement, cases)
