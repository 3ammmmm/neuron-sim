"""Trainium: nearest triangle subface witnesses, checked as in the simulator test."""

import pytest

from tests.contact.convex_ccd import test_convex_triangle_witness as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count', [1, 7, 129])
def test_subfaces_on_trainium(monkeypatch, count, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_subfaces(count, False, tmp_path)


def test_face_projection_axes_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_face_projection_axes(False, tmp_path)


def test_c_witness_exchange_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_c_witness_exchange(False, tmp_path, monkeypatch)
