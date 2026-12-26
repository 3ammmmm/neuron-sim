import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.primitives.support import reference as support
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.types import ConstraintType
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import START, joint_inputs

XML = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body><joint name="a" type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass="1"/>
<body pos=".3 0 0"><joint name="b" type="hinge" axis="0 0 1"/>
<geom type="capsule" fromto="0 0 0 .25 0 0" size=".03" mass=".6"/></body></body></worldbody>
<equality><joint joint1="b" joint2="a" polycoef="0 .5 0 0 0"/></equality>
<actuator><motor joint="a" gear="1"/></actuator></mujoco>'''
# Two coupled slides whose spheres rest in the floor: active contact rows beside the equality row.
CONTACT = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody><geom type="plane" size="2 2 .1"/>
<body pos="0 0 .1"><joint name="a" type="slide" axis="0 0 1"/><geom size=".1" mass="1" condim="1"/></body>
<body pos="1 0 .1"><joint name="b" type="slide" axis="0 0 1"/><geom size=".1" mass=".6" condim="1"/></body>
</worldbody><equality><joint joint1="b" joint2="a" polycoef="0 .5 0 0 0"/></equality>
<actuator><motor joint="a" gear="1"/></actuator></mujoco>'''


def coupled_case(options=None, xml=XML, qpos=None):
    """Two joints coupled by a joint equality, one motor, in a fixed state."""
    sim = Sim(xml, NENV, 'reference')
    sim.attach(actuation.Options() if options is None else options)
    rng = np.random.default_rng(101)
    sim.write(qpos=rng.uniform(-.4, .4, (NENV, 2)).astype(np.float32) if qpos is None else qpos,
              qvel=rng.uniform(-1, 1, (NENV, 2)).astype(np.float32),
              ctrl=rng.uniform(-1, 1, (NENV, 1)).astype(np.float32))
    return sim


@pytest.mark.parametrize('contact', [False, True])
def test_pd_constraint_projection_drives_free_directions_in_step(contact):
    """Only the active equality rows restrict the law; active contact rows (stored efc_type 0) do not."""
    name = 'pd_constraint_projection'
    xml, qpos = (CONTACT, np.full((NENV, 2), -.02, np.float32)) if contact else (XML, None)
    probe = coupled_case(xml=xml, qpos=qpos)
    probe.forward()
    model, data = probe._model, probe._data
    mass = support.full_m(model, data)
    inverse = np.linalg.inv(mass.astype(np.float64))
    response = ((inverse + inverse.swapaxes(1, 2)) / 2).astype(np.float32)
    constraints = make_constraint_layout(model)
    kinds = np.asarray(constraints.efc_type)
    rows = (kinds == ConstraintType.EQUALITY)[None, :] & data.efc_active
    if contact:
        touching = data.efc_active[:, constraints.ne + constraints.nf + constraints.nl:]
        assert touching.any(axis=1).all()
        assert not rows[:, constraints.ne:].any()
    jac = np.where(rows[..., None], data.efc_J, 0)
    before = probe.read(*START)
    inputs = joint_inputs(name)
    sim = coupled_case(actuation.Options(implicit_pd=actuation.ImplicitPD(mass_response=response, initial=inputs),
                                         pd_law=name), xml=xml, qpos=qpos)
    sim.step()
    delta_qvel, force, reaction, residual = ops.reference(name)(
        response, jac, inputs[f'{name}_target_qpos'] - before['qpos'], inputs[f'{name}_target_qvel'] - before['qvel'],
        before['qvel'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_force'], force)
    assert_array_equal(state[f'{name}_reaction'], reaction)
    assert_array_equal(state[f'{name}_delta_qvel'], delta_qvel)
    assert_array_equal(state[f'{name}_residual'], residual)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + force)
