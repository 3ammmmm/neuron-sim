"""postconstraint_contact_net_direction on a NeuronCore: the simulator cases, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import on_chip  # noqa: F401  (autouse)
from tests.sensors.contact import test_postconstraint_contact_net_direction as cases
from tests.sensors.contact.test_postconstraint_contact_net_direction import test_reject_wrong_direction  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('case,nenv', [('single', 1), ('full', 1), ('add', 129), ('cancel', 7)])
def test_direction(monkeypatch, tmp_path, case, nenv, cone):
    cases.test_direction(monkeypatch, tmp_path, 'nki', case, nenv, cone)
