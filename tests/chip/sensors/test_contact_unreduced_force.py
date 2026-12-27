"""contact_unreduced_force on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.contact import test_contact_unreduced_force as cases

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_force_frames(nenv, cone, tmp_path, record_property):
    cases.test_force_frames(nenv, cone, 'nki', tmp_path, record_property)


def test_contact_without_active_rows(tmp_path):
    cases.test_contact_without_active_rows('nki', tmp_path)
