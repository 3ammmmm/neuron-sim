"""cloth_bend_damping on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.core import test_cloth_bend_damping as kernel_cases
from tests.support.chip_launch import on_chip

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
