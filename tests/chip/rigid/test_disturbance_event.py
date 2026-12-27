"""Trainium: scheduled disturbance events in moving body frames, frame by frame against the NumPy reference with the
simulator test's checks."""

import pytest

from tests.rigid.loads import test_disturbance_event as simulated

pytestmark = pytest.mark.chip


def _on_chip(kernel, args):
    from tests.support import kernel_contract_checks as _testing

    with _testing.trainium_only() as scope:
        outputs = kernel.simulate_batch(*args)
    assert scope.launches == 1
    return outputs


@pytest.mark.parametrize('scenario', simulated.SCENARIOS)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_events_on_trainium(nenv, scenario):
    simulated._run(_on_chip, nenv, scenario)


def test_feedback_on_trainium():
    simulated._sequence(_on_chip)


def test_grouped_tail_on_trainium():
    simulated._run(_on_chip, 257, 'moving', group=2)
