"""Trainium: contact dimensions of fixed slots written as dense C-order rows, exactly as in the simulator test."""

import pytest

from tests.contact.slots import test_contact_dim_to_dense as simulated
from tests.contact.slots.test_contact_dim_to_dense import check_frame  # noqa: F401

pytestmark = pytest.mark.chip
on_chip = pytest.mark.parametrize('check_frame', [False], indirect=True, ids=['trainium'])


@on_chip
@pytest.mark.parametrize('lifted', [((1,),), ((1,), (0,)), ((0, 1), (0,)), ((0, 1, 2),) * 2])
def test_current_c_frame_on_trainium(monkeypatch, check_frame, lifted):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_current_c_frame(check_frame, lifted)


@on_chip
@pytest.mark.parametrize('nenv', [7, 129])
def test_only_one_slot_changes_on_trainium(monkeypatch, check_frame, nenv):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_only_one_slot_changes(check_frame, nenv)


@on_chip
def test_full_and_leading_holes_on_trainium(monkeypatch, check_frame):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_full_and_leading_holes(check_frame)
