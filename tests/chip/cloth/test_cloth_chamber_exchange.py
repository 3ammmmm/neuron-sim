"""cloth_chamber_exchange on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import pytest

from tests.cloth.loads import test_cloth_chamber_exchange as kernel_cases
from tests.support.chip_launch_cloth import on_chip

# The simulator module's fixtures, used here under their own names.
launch = kernel_cases.launch

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
@pytest.mark.parametrize('conductance,dt', [(0, 0.5), (1, 0)], ids=['closed', 'zero-step'])
def test_membrane_at_rest(launch, conductance, dt):
    with on_chip():
        kernel_cases.test_membrane_at_rest(launch, conductance, dt)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_kernel_competing_outlets(launch):
    with on_chip():
        kernel_cases.test_kernel_competing_outlets(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_reverse_and_external_supply(launch):
    with on_chip():
        kernel_cases.test_reverse_and_external_supply(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_dynamic_batches(launch):
    with on_chip():
        kernel_cases.test_dynamic_batches(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_disabled_collapsed_and_inverted(launch):
    with on_chip():
        kernel_cases.test_disabled_collapsed_and_inverted(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_sealed_without_ports(launch):
    with on_chip():
        kernel_cases.test_sealed_without_ports(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_incoming_not_available_until_next_step(launch):
    with on_chip():
        kernel_cases.test_incoming_not_available_until_next_step(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
@pytest.mark.parametrize('reverse', [False, True], ids=['oblique', 'reoriented'])
def test_oblique_faces(launch, reverse):
    with on_chip():
        kernel_cases.test_oblique_faces(launch, reverse)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_equal_pressure_no_drive(launch):
    with on_chip():
        kernel_cases.test_equal_pressure_no_drive(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_small_pressure_differences(launch):
    with on_chip():
        kernel_cases.test_small_pressure_differences(launch)


@pytest.mark.parametrize('launch', ['nki'], indirect=True)
def test_three_chamber_history(launch):
    with on_chip():
        kernel_cases.test_three_chamber_history(launch)
