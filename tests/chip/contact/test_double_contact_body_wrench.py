"""Trainium: body wrenches of two contacts on one pair, against MuJoCo C and the NumPy reference with the simulator
test's tolerances and witnesses."""

import pytest

from tests.contact.core import test_double_contact_body_wrench as simulated
from tests.contact.core.test_double_contact_body_wrench import family  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_double_contact_on_trainium(monkeypatch, tmp_path, family, nenv):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_double_contact(family, nenv, False, tmp_path)
