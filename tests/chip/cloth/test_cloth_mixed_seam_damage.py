"""cloth_mixed_seam_damage on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.seams import test_cloth_mixed_seam_damage as kernel_cases
from tests.cloth.seams.test_cloth_mixed_seam_damage import launch  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
@pytest.mark.parametrize('load', [(0.75, 0.0, 0.0, 0.0), (-0.4, 0.25, -0.25, 0.0), (0.0, 0.0, 0.0, -0.8), (0.4, 0.15, -0.1, 0.4)], ids=['opening', 'compressed_slip', 'fold', 'competition'])
def test_kernel_modes(launch, load):
    with on_chip():
        kernel_cases.test_kernel_modes(launch, load)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_kernel_history(launch):
    with on_chip():
        kernel_cases.test_kernel_history(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_invalid_reset(launch):
    with on_chip():
        kernel_cases.test_invalid_reset(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_reversed_wrapped(launch):
    with on_chip():
        kernel_cases.test_reversed_wrapped(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_shared_tail(launch):
    with on_chip():
        kernel_cases.test_shared_tail(launch)
