"""cloth_zip_seam on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.seams import test_cloth_zip_seam as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv,mode,steps', kernel_cases.CASES)
def test_nki(nenv, mode, steps):
    with on_chip():
        kernel_cases.test_nki(nenv, mode, steps)
