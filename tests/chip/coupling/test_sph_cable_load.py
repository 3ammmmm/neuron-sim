"""sph_cable_load on a NeuronCore: the simulator cases of test_sph_cable_load.py launched there.

Inputs, NumPy reference and comparison (tolerances included) are those of the simulator test; see
tests/support/chip_launch.py for how the launches reach the device.
"""

from unittest.mock import patch

import pytest

from tests.coupling.deformable import test_sph_cable_load as cases
from tests.support.chip_launch import device_fixture, device_variant, on_trainium

pytestmark = pytest.mark.chip


def _execute(level, kernel, data, folder):
    """The simulator level of ``cases._execute``, with one device launch per 128 environments."""
    assert level == 'nki'
    with patch.object(cases.numpy_ref, 'run', side_effect=AssertionError('host fallback')), on_trainium() as scope:
        before = scope.launches
        result = kernel.simulate(data)
    assert scope.launches - before == (data.nenv + 127) // 128
    return result


@pytest.fixture(autouse=True, scope='module')
def _launch_on_device():
    with patch.object(cases, '_execute', _execute):
        yield

program = device_fixture(cases.program, cases, scope='module')
mixed = device_fixture(cases.mixed, cases, scope='module')

test_mixed_on_trainium = device_variant(cases.test_mixed, cases, launched_in_setup=True)
test_rebind_on_trainium = device_variant(cases.test_rebind, cases)
test_single_contact_on_trainium = device_variant(cases.test_single_contact, cases, level='nki')
test_nki_entry_on_trainium = device_variant(cases.test_nki_entry, cases)
