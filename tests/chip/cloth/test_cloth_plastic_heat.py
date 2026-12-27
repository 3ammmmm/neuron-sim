"""cloth_plastic_heat on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.thermal import test_cloth_plastic_heat as kernel_cases
from tests.cloth.thermal.test_cloth_plastic_heat import run  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('axis', [0, 1])
def test_direction(run, axis):
    with on_chip():
        kernel_cases.test_direction(run, axis)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('scale', [0.0, 0.75, 1.0625])
def test_elastic(run, scale):
    with on_chip():
        kernel_cases.test_elastic(run, scale)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_hold_unload_reload(run):
    with on_chip():
        kernel_cases.test_hold_unload_reload(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('sign', [-1, 1])
def test_reverse_shear(run, sign):
    with on_chip():
        kernel_cases.test_reverse_shear(run, sign)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared(run, nenv):
    with on_chip():
        kernel_cases.test_shared(run, nenv)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_corner_uv_and_frozen_history(run):
    with on_chip():
        kernel_cases.test_corner_uv_and_frozen_history(run)
