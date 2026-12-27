"""Trainium: shaped disturbance envelopes in moving frames over step sequences, pulses, inactive slots and cancellation,
against the NumPy reference with the simulator test's checks."""

import pytest

from tests.rigid.loads import test_disturbance_envelope as simulated

pytestmark = pytest.mark.chip


def _on_chip(kernel, data):
    from tests.support import kernel_contract_checks as _testing

    with _testing.trainium_only() as scope:
        result = kernel.simulate(data)
    assert scope.launches == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('linear', [False, True])
def test_sequence_on_trainium(nenv, linear):
    simulated.sequence(_on_chip, nenv, linear)


def test_grouped_tail_on_trainium():
    simulated.sequence(_on_chip, 257, True, 2)


@pytest.mark.parametrize(('gains', 'expected'), simulated.PULSES)
def test_pulse_on_trainium(gains, expected):
    simulated.pulse(_on_chip, gains, expected)


@pytest.mark.parametrize('slots', [0, 7])
def test_inactive_on_trainium(slots):
    simulated.inactive(_on_chip, slots)


def test_cancel_large_load_on_trainium():
    simulated.cancel(_on_chip)
