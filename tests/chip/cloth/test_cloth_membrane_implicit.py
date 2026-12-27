"""cloth_membrane_implicit on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_membrane_implicit as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('name,count,rounds', kernel_cases.CASES)
def test_step(level, name, count, rounds, tmp_path):
    with on_chip():
        kernel_cases.test_step(level, name, count, rounds, tmp_path)


def test_nki_single_face():
    with on_chip():
        kernel_cases.test_nki_single_face()
