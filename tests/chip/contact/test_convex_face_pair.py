"""Trainium: the face-pair manifold geometry of two convex faces, checked as in the simulator test."""

import pytest

from tests.contact.convex_ccd import test_convex_face_pair as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('tied,count', [(True, 1), (False, 7), (True, 129)])
def test_geometry_on_trainium(monkeypatch, tmp_path, tied, count):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_geometry(tied, count, 1, tmp_path)
