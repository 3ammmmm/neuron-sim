"""cloth_radiative_heat on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.thermal import test_cloth_radiative_heat as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
run = kernel_cases.run

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('kelvin', [0, 313.25])
def test_kernel_equilibrium(run, kelvin):
    with on_chip():
        kernel_cases.test_kernel_equilibrium(run, kelvin)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_scale_and_zero_step(run):
    with on_chip():
        kernel_cases.test_scale_and_zero_step(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_sides(run):
    with on_chip():
        kernel_cases.test_sides(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_collinear_and_insulated(run):
    with on_chip():
        kernel_cases.test_collinear_and_insulated(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_reject_below_absolute_zero(run):
    with on_chip():
        kernel_cases.test_reject_below_absolute_zero(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('count', [1, 129])
def test_dynamic_frames(run, count):
    with on_chip():
        kernel_cases.test_dynamic_frames(run, count)
