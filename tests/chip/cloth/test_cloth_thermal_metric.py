"""cloth_thermal_metric on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.thermal import test_cloth_thermal_metric as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('kind', kernel_cases.CASES)
@pytest.mark.parametrize('count', [1, 7, 129])
def test_simulation(kind, count):
    with on_chip():
        kernel_cases.test_simulation(kind, count)


def test_cycle():
    with on_chip():
        kernel_cases.test_cycle()


def test_reordered_faces_and_wide_batch():
    with on_chip():
        kernel_cases.test_reordered_faces_and_wide_batch()


@pytest.mark.parametrize('delta', [-8, 0, 8, 16])
def test_one_face(delta):
    with on_chip():
        kernel_cases.test_one_face(delta)


def test_invalid_inputs():
    with on_chip():
        kernel_cases.test_invalid_inputs()
