"""Continuous two-slider tendon drives, with a direct chord for fault injection."""

import mujoco
import numpy as np

from neuron_sim.rigid.tendons.tendon.static import PATH_WRITES
from neuron_sim.rigid.core.acceleration import reference as acceleration
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.rigid.tendons.tendon import reference as tendon
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.rigid.core.velocity import reference as velocity
from tests.support.segment_chip_measure import mjref

STAGES = (tendon, transmission, velocity, actuation, acceleration, integrate_euler)
REQUIRED = tuple(stage.BINDING.segment for stage in STAGES)
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
FORCES = ('qfrc_actuator', 'qfrc_smooth', 'qacc_smooth', 'qacc')
OUTPUTS = tuple(name for stage in STAGES for name in stage.BINDING.writes
                if name not in ('act', 'act_dot')) + ('qacc',)
READS = sorted({name for stage in STAGES for name in stage.BINDING.reads} | set(OUTPUTS))
NENV = 7
CONTROLS = (.875, -.5, .25, -.75)


def source(kind):
    route = {
        'fixed': '''<fixed name="drive"><joint joint="left" coef="1.5"/>
                    <joint joint="right" coef="-.75"/></fixed>''',
        'sphere': '''<spatial name="drive"><site site="start"/><geom geom="ball"/>
                     <site site="end"/></spatial>''',
        'chord': '<spatial name="drive"><site site="start"/><site site="end"/></spatial>',
    }[kind]
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" timestep=".03125" jacobian="sparse"><flag constraint="disable"/></option>
      <worldbody>
        <geom name="ball" type="sphere" size=".5"/>
        <body pos="-1 0 0"><joint name="left" type="slide" axis="0 1 0"/>
          <geom size=".125" mass="2"/><site name="start"/></body>
        <body pos="1 0 0"><joint name="right" type="slide" axis="0 1 0"/>
          <geom size=".125" mass="4"/><site name="end"/></body>
      </worldbody>
      <tendon>{route}</tendon>
      <actuator><general tendon="drive" gear="1.5" biastype="affine" biasprm="0 -.25 -.5"/></actuator>
    </mujoco>''')


def case(kind):
    rows = np.arange(NENV, dtype=np.float32)
    return dict(source=mjref.round_model_f32(source(kind)), nenv=NENV,
                inputs=dict(qpos=np.column_stack((.125 + rows / 64, .25 - rows / 128)),
                            qvel=np.column_stack((.375 + rows / 64, .125 + rows / 128))),
                frames=[dict(ctrl=control + rows[:, None] / 64) for control in CONTROLS])


def advance(model, entry, geometry=None):
    states = []
    for env in range(NENV):
        state = mujoco.MjData(model)
        for name in (*STATE, 'ctrl'):
            setattr(state, name, entry[name][env])
        mujoco.mj_step(model, state)
        assert not state.warning.number.any()
        states.append(state)
    result = {name: np.stack([mjref.dense(model, state, name) for state in states]) for name in OUTPUTS}
    if geometry is not None:
        for env, state in enumerate(states):
            for name in tendon.BINDING.reads:
                target = getattr(state, name)
                target[:] = geometry[name][env].reshape(target.shape)
            mujoco.mj_tendon(model, state)
        for name in (*PATH_WRITES, 'ten_length', 'ten_J'):
            result[name] = np.stack([mjref.dense(model, state, name) for state in states])
    return result
