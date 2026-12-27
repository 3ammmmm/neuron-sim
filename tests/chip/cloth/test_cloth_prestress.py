"""cloth_prestress on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.core import test_cloth_prestress as kernel_cases
from tests.cloth.core.test_cloth_prestress import run  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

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
