"""Trainium: the four-point face manifold selected from a contour, checked against the source records and the face
reference as in the simulator test."""

import pytest

from tests.contact.convex_ccd import test_convex_face_four as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_device_on_trainium(monkeypatch, tmp_path, nenv):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_device(nenv, False, tmp_path)


def test_repeated_contour_vertex_on_trainium(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_repeated_contour_vertex()
