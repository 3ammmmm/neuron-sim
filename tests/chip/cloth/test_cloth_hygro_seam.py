"""cloth_hygro_seam on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.seams import test_cloth_hygro_seam as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
launch = kernel_cases.launch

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
