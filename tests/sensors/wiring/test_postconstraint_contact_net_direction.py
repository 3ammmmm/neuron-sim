"""postconstraint_contact_net_direction in the step: Options(writeback=...) writes the net CONTACT forces."""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime import plan
from neuron_sim.sim import Sim
from tests.sensors.contact.test_postconstraint_contact_net_direction import BALL

STEPS = 3


def _source():
    return mujoco.MjModel.from_xml_string(BALL.format(cone='pyramidal', height=-.0625, dim=4))


def test_postconstraint_contact_net_direction_refusals():
    with pytest.raises(NotImplementedError, match='kernel'):
        Sim(_source(), 1, options=(ns.sensors.Options(writeback='postconstraint_contact_net_direction'),))


@pytest.mark.simulator
def test_postconstraint_contact_net_direction_in_the_step():
    nenv = 2
    plain = Sim(_source(), nenv, 'simulator')
    fused = Sim(_source(), nenv, 'simulator',
                options=(ns.sensors.Options(writeback='postconstraint_contact_net_direction'),))
    names = [step.name for step in plan.build_plan(fused._model).steps]
    assert 'postconstraint_contact_net_direction' in names and 'sensor_contact' not in names
    for sim in (plain, fused):
        sim.step(STEPS)
    expected = plain.read('sensordata')['sensordata']
    np.testing.assert_allclose(fused.read('sensordata')['sensordata'], expected, rtol=1e-5, atol=1e-6)
    assert np.any(expected[:, :-1] != 0)
    assert np.any(fused.read('cfrc_ext')['cfrc_ext'] != 0)


EQUALITY = '''<mujoco><option cone="pyramidal"/><worldbody>
  <geom name="floor" type="plane" size="2 2 .125"/>
  <body pos="0 0 .125"><freejoint/><geom name="ball" size=".15625"/><site name="s"/></body>
  <body name="hang" pos=".5 0 .5"><freejoint/><geom size=".0625"/></body>
</worldbody><equality><connect body1="hang" anchor="0 0 0"/></equality><sensor>
  <contact geom1="floor" geom2="ball" reduce="netforce" data="force"/>
  <force site="s"/>
</sensor></mujoco>'''


@pytest.mark.simulator
def test_postconstraint_contact_net_direction_keeps_equality_wrench():
    """With a force sensor, rne_postconstraint writes cfrc_ext (equality wrench included) and the kernel keeps it."""
    nenv = 2
    source = mujoco.MjModel.from_xml_string(EQUALITY)
    plain = Sim(source, nenv, 'simulator')
    fused = Sim(source, nenv, 'simulator',
                options=(ns.sensors.Options(writeback='postconstraint_contact_net_direction'),))
    names = [step.name for step in plan.build_plan(fused._model).steps]
    assert 'rne_postconstraint' in names
    assert names.index('rne_postconstraint') < names.index('postconstraint_contact_net_direction')
    for sim in (plain, fused):
        sim.step(STEPS)
    expected = plain.read('cfrc_ext')['cfrc_ext']
    assert np.any(expected[:, 2] != 0)
    np.testing.assert_allclose(fused.read('cfrc_ext')['cfrc_ext'], expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(fused.read('sensordata')['sensordata'], plain.read('sensordata')['sensordata'],
                               rtol=1e-5, atol=1e-5)
