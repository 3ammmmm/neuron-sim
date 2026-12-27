"""Trainium: clipped impulse envelopes over unequal steps, cancellation and reset, against the NumPy reference with the
simulator test's checks."""

import pytest

from tests.rigid.loads import test_impulse_envelope as simulated

pytestmark = pytest.mark.chip


@pytest.fixture
def launches(monkeypatch):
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


@pytest.mark.parametrize(('case', 'nenv', 'times'), [
    ('breakpoints', 1, [(0, .75)]),
    ('linear', 7, [(.25, .75)]),
    ('unequal', 7, [(0, .125), (.125, .625), (.625, 1.5)]),
    ('short', 1, [(0, 1)]),
    ('overlap', 7, [(0, .625)]),
    ('cancel', 7, [(0, .25), (.25, .75), (.75, 1.5)]),
    ('replay_gap', 1, [(0, .25), (0, .25), (.5, 1.5)]),
    ('reset', 7, [(0, .625), (.125, .875)]),
    ('invalid', 7, [(0, 1.25)]),
    ('tail', 129, [(0, .5)]),
])
def test_impulse_envelope_on_trainium(launches, case, nenv, times, tmp_path):
    simulated.test_impulse_envelope('nki', case, nenv, times, tmp_path)
    assert launches == [(nenv + 127) // 128] * len(times)
