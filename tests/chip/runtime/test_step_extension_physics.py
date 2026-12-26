"""Public trn execution, with the same assertions as the reference and simulator runs."""

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from tests.runtime.test_step_extension_physics import CONTACT_FAILURES, DRIVE, POST, check_drive, check_history, check_material
from tests.runtime.test_step_extension_physics import probes as probes
from tests.runtime.test_step_extension_behaviour import implementations as implementations

pytestmark = pytest.mark.chip


def test_history():
    check_history('trn', 129)


@pytest.mark.parametrize('drive', [POST, DRIVE], ids=['correct', 'replace'])
def test_drive(drive):
    check_drive('trn', drive)


@pytest.mark.parametrize('material', [False, True])
def test_material(monkeypatch, material):
    from neuron_sim.runtime import device as _device

    dispatch = _device._dispatch
    contacts = []

    def traced(model, data, segment, launches, *args, **kwargs):
        start = len(launches)
        result = dispatch(model, data, segment, launches, *args, **kwargs)
        if segment == 'contact_assemble':
            assert isinstance(data, _device.DeviceData)
            leaves = launches[start:]
            assert leaves and all(leaf['executed'] == 'chip' and leaf['nenv'] == 7 for leaf in leaves)
            contacts.append(segment)
        return result

    monkeypatch.setattr(_device, '_dispatch', traced)
    sim = check_material('trn', material)
    assert contacts == ['contact_assemble'] * 3

    fields = ['qpos', 'qvel', 'time', 'memory', 'contact_includemargin', 'efc_margin']
    if material:
        fields.append('restitution_target')
    before = sim.read(*fields)

    def fail_contact(model, data, segment, *args, **kwargs):
        if segment == 'contact_assemble':
            attempts.append(segment)
            guard.setattr(_device, '_launch', forbidden)
            guard.setattr(_device, '_resident_launch', forbidden)
            raise error
        return dispatch(model, data, segment, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail('contact leaf reissued after dispatch failure')

    for failure, message in CONTACT_FAILURES:
        error = failure(message)
        attempts = []
        with monkeypatch.context() as guard:
            guard.setattr(_device, '_dispatch', fail_contact)
            with pytest.raises(failure) as caught:
                sim.step()
        assert caught.value is error and attempts == ['contact_assemble']
        assert launcher.last_run() is None
        for field, value in sim.read(*fields).items():
            np.testing.assert_array_equal(value, before[field])
