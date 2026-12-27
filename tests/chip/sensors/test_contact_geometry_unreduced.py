"""contact_geometry_unreduced on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.contact import test_contact_geometry_unreduced as cases
from tests.sensors.contact.test_contact_geometry_unreduced import test_stable_pair_and_guards  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frames(nenv, tmp_path):
    cases.test_frames(nenv, 'nki', tmp_path)


def test_retained_sources_move(tmp_path):
    cases.test_retained_sources_move('nki', tmp_path)
