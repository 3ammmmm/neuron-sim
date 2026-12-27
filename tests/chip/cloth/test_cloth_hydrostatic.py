"""cloth_hydrostatic on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.loads import test_cloth_hydrostatic as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
check = kernel_cases.check

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('check', ['nki'], indirect=True)
@pytest.mark.parametrize('heights', [(-1, 0, 1), (0, 0, 1), (-1, 1, 1)])
def test_crossing(check, heights):
    with on_chip():
        kernel_cases.test_crossing(check, heights)


@pytest.mark.parametrize('check', ['nki'], indirect=True)
def test_dry_wet_cancellation(check):
    with on_chip():
        kernel_cases.test_dry_wet_cancellation(check)


@pytest.mark.parametrize('check', ['nki'], indirect=True)
def test_kernel_degenerate(check):
    with on_chip():
        kernel_cases.test_kernel_degenerate(check)


@pytest.mark.parametrize('check', ['nki'], indirect=True)
def test_pressure_center(check):
    with on_chip():
        kernel_cases.test_pressure_center(check)


@pytest.mark.parametrize('check', ['nki'], indirect=True)
@pytest.mark.parametrize('count', [7, 129])
def test_rotated_shared(check, count):
    with on_chip():
        kernel_cases.test_rotated_shared(check, count)


def test_nki_wrong_pressure_center(monkeypatch):
    with on_chip():
        kernel_cases.test_nki_wrong_pressure_center(monkeypatch)
