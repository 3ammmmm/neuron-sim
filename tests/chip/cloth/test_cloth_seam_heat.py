"""cloth_seam_heat on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.seams import test_cloth_seam_heat as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', kernel_cases.CASES)
def test_nki(case):
    with on_chip():
        kernel_cases.test_nki(case)


def test_nki_resident():
    with on_chip():
        kernel_cases.test_nki_resident()
