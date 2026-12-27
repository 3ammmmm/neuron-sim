"""cloth_thermal_bend on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.thermal import test_cloth_thermal_bend as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
launch = kernel_cases.launch

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_isothermal(launch):
    with on_chip():
        kernel_cases.test_isothermal(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_reverse_gradient(launch):
    with on_chip():
        kernel_cases.test_reverse_gradient(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_angle_branches(launch):
    with on_chip():
        kernel_cases.test_angle_branches(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_degenerate_and_inactive(launch):
    with on_chip():
        kernel_cases.test_degenerate_and_inactive(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
@pytest.mark.parametrize('count', [7, 129])
def test_shared_nodes(launch, count):
    with on_chip():
        kernel_cases.test_shared_nodes(launch, count)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_cooling_history(launch):
    with on_chip():
        kernel_cases.test_cooling_history(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_invalid_depth(launch):
    with on_chip():
        kernel_cases.test_invalid_depth(launch)
