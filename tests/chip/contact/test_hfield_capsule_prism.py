"""Trainium: capsule contacts against one height-field prism, against MuJoCo C as in the simulator test."""

import pytest

from tests.contact.hfield import test_hfield_capsule_prism as simulated
from tests.contact.hfield.test_hfield_capsule_prism import metrics  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count', [1, 31, 129])
def test_prism_on_trainium(monkeypatch, metrics, count):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated._run(metrics, count)
