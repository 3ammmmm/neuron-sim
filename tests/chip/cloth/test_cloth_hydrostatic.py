"""cloth_hydrostatic on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.loads import test_cloth_hydrostatic as kernel_cases
from tests.cloth.loads.test_cloth_hydrostatic import check  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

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
