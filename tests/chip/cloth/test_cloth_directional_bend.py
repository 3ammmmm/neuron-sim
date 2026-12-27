"""cloth_directional_bend on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.core import test_cloth_directional_bend as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
run = kernel_cases.run

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('swap', [False, True])
def test_axes(run, swap):
    with on_chip():
        kernel_cases.test_axes(run, swap)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_isotropic_and_silent(run):
    with on_chip():
        kernel_cases.test_isotropic_and_silent(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('count,group', [(7, 2), (129, 1)])
def test_kernel_rotated_shared_nodes(run, count, group):
    with on_chip():
        kernel_cases.test_kernel_rotated_shared_nodes(run, count, group)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('case', ['left_uv', 'right_uv', 'boundary', 'inactive'])
def test_isolation(run, case):
    with on_chip():
        kernel_cases.test_isolation(run, case)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_dynamic_collapse(run):
    with on_chip():
        kernel_cases.test_dynamic_collapse(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_wrap_and_relaxed(run):
    with on_chip():
        kernel_cases.test_wrap_and_relaxed(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_threshold(run):
    with on_chip():
        kernel_cases.test_threshold(run)
