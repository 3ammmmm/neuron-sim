"""cloth_prestress on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_prestress as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
run = kernel_cases.run

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('count', [1, 129])
def test_free_contraction(run, count):
    with on_chip():
        kernel_cases.test_free_contraction(run, count)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('count', [1, 129])
def test_fixed_edge(run, count):
    with on_chip():
        kernel_cases.test_fixed_edge(run, count)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_materials(run, count):
    with on_chip():
        kernel_cases.test_shared_materials(run, count)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('count', [1, 129])
def test_kernel_common_rotation(run, count):
    with on_chip():
        kernel_cases.test_kernel_common_rotation(run, count)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_swapped_axes(run):
    with on_chip():
        kernel_cases.test_swapped_axes(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_dynamic_frames(run, monkeypatch):
    with on_chip():
        kernel_cases.test_dynamic_frames(run, monkeypatch)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_degenerate_and_collapsed(run):
    with on_chip():
        kernel_cases.test_degenerate_and_collapsed(run)
