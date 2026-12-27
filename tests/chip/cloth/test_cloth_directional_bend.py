"""cloth_directional_bend on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.core import test_cloth_directional_bend as kernel_cases
from tests.cloth.core.test_cloth_directional_bend import run  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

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
