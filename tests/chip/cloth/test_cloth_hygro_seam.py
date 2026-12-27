"""cloth_hygro_seam on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.seams import test_cloth_hygro_seam as kernel_cases
from tests.cloth.seams.test_cloth_hygro_seam import launch  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_shared_nodes(launch):
    with on_chip():
        kernel_cases.test_shared_nodes(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_kernel_swap_sides(launch):
    with on_chip():
        kernel_cases.test_kernel_swap_sides(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_reverse_water(launch):
    with on_chip():
        kernel_cases.test_reverse_water(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_cycle(launch):
    with on_chip():
        kernel_cases.test_cycle(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_collapsed_frames(launch):
    with on_chip():
        kernel_cases.test_collapsed_frames(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_invalid_material(launch):
    with on_chip():
        kernel_cases.test_invalid_material(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_release(launch):
    with on_chip():
        kernel_cases.test_release(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_wrap(launch):
    with on_chip():
        kernel_cases.test_wrap(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_tail(launch):
    with on_chip():
        kernel_cases.test_tail(launch)


@pytest.mark.parametrize('fault', ['direction', 'endpoint', 'history'])
def test_nki_mutation(monkeypatch, fault):
    with on_chip():
        kernel_cases.test_nki_mutation(monkeypatch, fault)
