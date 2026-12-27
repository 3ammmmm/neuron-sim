"""cloth_seam_friction_heat on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.seams import test_cloth_seam_friction_heat as kernel_cases
from tests.cloth.seams.test_cloth_seam_friction_heat import run  # noqa: F401  (fixtures)
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('mode', ['forward', 'reverse', 'driving', 'stick', 'broken', 'comoving'])
def test_applied_work(run, mode):
    with on_chip():
        kernel_cases.test_applied_work(run, mode)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('field', ['dt', 'heat_fraction', 'tangential_force'])
def test_zero_source(run, field):
    with on_chip():
        kernel_cases.test_zero_source(run, field)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
def test_no_reuse_of_work(run):
    with on_chip():
        kernel_cases.test_no_reuse_of_work(run)


@pytest.mark.parametrize('run', ['nki'], indirect=True)
@pytest.mark.parametrize('nenv', [7, 129])
def test_sample_shared_nodes(run, nenv):
    with on_chip():
        kernel_cases.test_sample_shared_nodes(run, nenv)
