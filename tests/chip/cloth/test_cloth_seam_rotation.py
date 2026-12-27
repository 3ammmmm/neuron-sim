"""cloth_seam_rotation on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.seams import test_cloth_seam_rotation as kernel_cases
from tests.cloth.seams.test_cloth_seam_rotation import launch  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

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
