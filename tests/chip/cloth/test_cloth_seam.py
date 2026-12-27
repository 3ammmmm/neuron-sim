"""cloth_seam on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.seams import test_cloth_seam as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 1), (129, 2)])
@pytest.mark.parametrize('case', ['shared', 'reroute', 'partial', 'ends'])
def test_stitches(count, group, case):
    with on_chip():
        kernel_cases.test_stitches(count, group, case)


def test_kernel_same_build(monkeypatch):
    with on_chip():
        kernel_cases.test_kernel_same_build(monkeypatch)


@pytest.mark.parametrize('fault', ['ownership', 'missing'])
def test_reject_bad_assembly(monkeypatch, fault):
    with on_chip():
        kernel_cases.test_reject_bad_assembly(monkeypatch, fault)


@pytest.mark.parametrize('case', ['reverse', 'swap'])
def test_orientation(case):
    with on_chip():
        kernel_cases.test_orientation(case)


@pytest.mark.parametrize('case', ['released', 'fixed', 'coincident', 'elastic', 'damping'])
def test_limits(case):
    with on_chip():
        kernel_cases.test_limits(case)


def test_unequal_edges():
    with on_chip():
        kernel_cases.test_unequal_edges()
