"""Signed hinge springs on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_hinge_bending as case
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('angle, rest', case.FOLDS)
def test_kernel_fold(angle, rest):
    with on_chip():
        case.test_kernel_fold(angle, rest)


def test_kernel_pi_tie():
    with on_chip():
        case.test_kernel_pi_tie()


@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_frames(count, group):
    with on_chip():
        case.test_frames(count, group)


@pytest.mark.parametrize('slot', [2, 3])
def test_threshold(slot):
    with on_chip():
        case.test_threshold(slot)


def test_inactive():
    with on_chip():
        case.test_inactive()
