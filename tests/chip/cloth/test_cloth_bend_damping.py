"""cloth_bend_damping on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_bend_damping as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize('case', kernel_cases.CASES)
def test_response(case, level, tmp_path):
    with on_chip():
        kernel_cases.test_response(case, level, tmp_path)


def test_nki_broadcast():
    with on_chip():
        kernel_cases.test_nki_broadcast()


def test_empty_and_invalid_inputs():
    with on_chip():
        kernel_cases.test_empty_and_invalid_inputs()
