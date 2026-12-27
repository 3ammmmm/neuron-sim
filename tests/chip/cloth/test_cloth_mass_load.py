"""cloth_mass_load on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.loads import test_cloth_mass_load as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['level1'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', kernel_cases.CASES)
def test_cloth(level, nenv, case, tmp_path):
    with on_chip():
        kernel_cases.test_cloth(level, nenv, case, tmp_path)


def test_level1_closed_form():
    with on_chip():
        kernel_cases.test_level1_closed_form()


def test_level1_no_faces():
    with on_chip():
        kernel_cases.test_level1_no_faces()
