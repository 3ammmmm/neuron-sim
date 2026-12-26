"""sensor_acc_mixed_writeback in the step: Options(writeback=...) replaces the acceleration-stage sensor segments."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime import plan
from neuron_sim.sim import Sim
from tests.sensors.core.test_sensor_acc_mixed_writeback import _model

ORDER = 'joint-contact-frame'
STEPS = 3


def test_sensor_acc_mixed_writeback_refused_on_reference():
    with pytest.raises(NotImplementedError, match='kernel'):
        Sim(_model(ORDER), 1, options=(ns.sensors.Options(writeback='sensor_acc_mixed_writeback'),))
    with pytest.raises(ValueError, match='writeback'):
        ns.sensors.Options(writeback='sensor_acc_scalar')


@pytest.mark.simulator
def test_sensor_acc_mixed_writeback_in_the_step():
    nenv = 3
    plain = Sim(_model(ORDER), nenv, 'simulator')
    fused = Sim(_model(ORDER), nenv, 'simulator',
                options=(ns.sensors.Options(writeback='sensor_acc_mixed_writeback'),))
    names = [step.name for step in plan.build_plan(fused._model).steps]
    assert 'sensor_acc_mixed_writeback' in names
    assert not {'sensor_acc_scalar', 'sensor_acc_frame', 'sensor_contact'} & set(names)
    assert names.index('rne_postconstraint') < names.index('sensor_acc_mixed_writeback')
    ctrl = np.full((nenv, 1), .31, np.float32)
    for sim in (plain, fused):
        sim.write(ctrl=ctrl)
        sim.step(STEPS)
    expected = plain.read('sensordata')['sensordata']
    np.testing.assert_allclose(fused.read('sensordata')['sensordata'], expected, rtol=1e-5, atol=1e-6)
    assert np.any(expected != 0)
