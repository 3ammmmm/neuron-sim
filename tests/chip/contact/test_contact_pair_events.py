"""Trainium: contact pair start, stay and end events over the frame sequences of the simulator test, against the
NumPy reference with the same error bounds."""

import pytest

from tests.contact.core import test_contact_pair_events as simulated

pytestmark = pytest.mark.chip


def _on_chip(args, previous):
    from neuron_sim.contact.core.contact_pair_events import kernel as device
    from tests.support import kernel_contract_checks as _testing

    spec, data = device.bind(*args, previous)
    kernel = device.build(spec)
    with _testing.trainium_only() as scope:
        result = kernel.simulate(data)
    assert scope.launches == (data.nenv + 127) // 128
    return simulated._decode(args, result.events)


@pytest.mark.parametrize('case', simulated.CASES)
def test_frames_on_trainium(case, record_property):
    simulated._kernel_check(case, _on_chip, record_property)


def test_group_lanes_on_trainium():
    """Two environments per partition (G = 2) on the chip give the reference events."""
    from neuron_sim.contact.core.contact_pair_events import kernel as device
    from tests.support import kernel_contract_checks as _testing

    args = simulated._inputs('tail', 0)
    spec, data = device.bind(*args)
    kernel = device.build(spec, G=2)
    with _testing.trainium_only() as scope:
        events = kernel.simulate(data).events
    assert scope.launches == 1
    assert device.unpack(args[3], events) == simulated.reference(*args)
