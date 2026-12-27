"""cloth_seam_rotation on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.seams import test_cloth_seam_rotation as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
launch = kernel_cases.launch

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_signed_response(launch):
    with on_chip():
        kernel_cases.test_signed_response(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_reversed_damping(launch):
    with on_chip():
        kernel_cases.test_reversed_damping(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_release_and_degeneracy(launch):
    with on_chip():
        kernel_cases.test_release_and_degeneracy(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_angle_history(launch):
    with on_chip():
        kernel_cases.test_angle_history(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_invalid_material(launch):
    with on_chip():
        kernel_cases.test_invalid_material(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
@pytest.mark.parametrize('count, reverse', [(7, True), (129, False)])
def test_nonmatching_shared_nodes(launch, count, reverse):
    with on_chip():
        kernel_cases.test_nonmatching_shared_nodes(launch, count, reverse)
