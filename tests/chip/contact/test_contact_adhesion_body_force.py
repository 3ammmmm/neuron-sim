"""Trainium: net contact wrenches with slot-aligned adhesive pulls from solved frames, against MuJoCo C and the NumPy
reference with the simulator test's tolerances and witnesses."""

import pytest

from tests.contact.material import test_contact_adhesion_body_force as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('count', [1, 17, 129])
def test_contact_adhesion_on_trainium(monkeypatch, tmp_path, count, cone):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_contact_adhesion(count, cone, False, tmp_path)
