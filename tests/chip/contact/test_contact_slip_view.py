"""Trainium: contact slip, power and work history from the contact sequences of the simulator test, one launch per
128 environments, against the NumPy reference with the simulator test's checks."""

import pytest

from tests.contact.core import test_contact_slip_view as simulated
from tests.contact.core.test_contact_slip_view import model  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.fixture
def launches(monkeypatch):
    """Every kernel launch of the simulator test body goes to the NeuronCore; yields the launch count per call."""
    from tests.support import kernel_contract_checks as _testing

    counts = []
    launch = simulated._launch

    def on_chip(kernel, fields, level, folder):
        assert level == 'nki'
        with _testing.trainium_only() as scope:
            result = launch(kernel, fields, level, folder)
        counts.append(scope.launches)
        return result

    monkeypatch.setattr(simulated, '_launch', on_chip)
    return counts


@pytest.mark.parametrize('case,nenv,frames', [
    ('rolling', 1, 1), ('offset', 7, 1), ('reverse', 3, 2), ('same_body', 1, 1),
    ('frame', 5, 2), ('history', 7, 5), ('reset', 129, 2), ('full', 129, 2), ('empty', 1, 1),
])
def test_motion_on_trainium(model, launches, case, nenv, frames, tmp_path):  # noqa: F811
    simulated.test_motion(model, 'nki', case, nenv, frames, tmp_path)
    assert launches == [(nenv + 127) // 128] * frames


def test_motion_with_a_body_table_on_trainium(model, launches):  # noqa: F811
    simulated.test_motion_with_a_body_table(model)
    assert launches == [1]
