"""cloth_plastic_metric on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_plastic_metric as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
run = kernel_cases.run

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('run', ['level1'], indirect=True)
@pytest.mark.parametrize('swap', [False, True])
def test_history(run, swap):
    with on_chip():
        kernel_cases.test_history(run, swap)


@pytest.mark.parametrize('run', ['level1'], indirect=True)
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 2), (129, 1)])
def test_shared(run, nenv, group):
    with on_chip():
        kernel_cases.test_shared(run, nenv, group)


@pytest.mark.parametrize('run', ['level1'], indirect=True)
def test_degenerate_and_collapsed(run):
    with on_chip():
        kernel_cases.test_degenerate_and_collapsed(run)


@pytest.mark.parametrize('run', ['level1'], indirect=True)
def test_switch_faces(run):
    with on_chip():
        kernel_cases.test_switch_faces(run)


def test_level1_wrong_assembly_and_stale_history(monkeypatch):
    with on_chip():
        kernel_cases.test_level1_wrong_assembly_and_stale_history(monkeypatch)
