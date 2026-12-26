"""Post-integration resident queries against a query-free Trainium trajectory and MuJoCo C."""

import mujoco
import numpy as np

from neuron_sim.rigid.core.dynamics_query.host import extension
from neuron_sim.sim import Sim
from neuron_sim.rigid.core.dynamics_query.static import DynamicsQuery
from tests.rigid.core.test_dynamics_query import reference
from tests.support.extension_case_runner import require

XML = '''<mujoco>
<option timestep=".0125"><flag contact="disable"/></option>
<default><joint armature=".06"/><geom type="box" size=".05 .04 .12" mass=".35" pos="0 0 -.14"/></default>
<worldbody><body><joint axis="0 1 0"/><geom/>
  <body pos="0 0 -.31"><joint axis="1 0 0"/><geom/></body>
</body></worldbody></mujoco>'''
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart', 'qacc', 'qfrc_bias')


def trajectory(count, seed):
    rng = np.random.default_rng(seed)
    pose, speed = rng.uniform(-.9, .9, (2, count, 2)).astype(np.float32)
    pose[::5] = speed[::5] = 0
    inputs = dict(qpos=pose, qvel=speed, time=np.zeros(count, np.float32))
    frames = [dict(points=rng.uniform(-.6, .6, (count, 3)).astype(np.float32),
                   body_ids=1 + (np.arange(count, dtype=np.int32) + frame) % 2) for frame in range(4)]
    return inputs, frames


def cases(capability, seed):
    require(capability == 'dynamics_query', 'expected dynamics_query')
    count = 7
    inputs, frames = trajectory(count, seed)
    model = mujoco.MjModel.from_xml_string(XML)
    control = Sim(XML, count, device='trn')

    def expected(entry):
        if not entry['time'].any():
            control.reset()
            control.write(**inputs)
        for name, value in control.read(*inputs).items():
            require(value.tobytes() == entry[name].tobytes(), f'{name}: diverged before step')
        control.step()
        state = control.read(*STATE)
        result, bias = reference(model, control, entry['body_ids'], entry['points'], np.arange(count))
        values = result._asdict()
        for name in ('jacp', 'jacr'):
            values[name] = values[name].swapaxes(1, 2)
        rules = {name: dict(kind='exact') for name in state}
        rules.update({name: dict(kind='float') for name in values})
        rules['coriolis'] = dict(kind='sum', terms=[bias, -result.gravity], rounds=1)
        return state | {name: value.astype(np.float32) for name, value in values.items()}, rules

    yield dict(name='coupled_hinges', capability=capability, source=XML, nenv=count, inputs=inputs,
               extensions=(extension(),), segments=[capability], models={}, frames=frames,
               outputs=[*STATE, *DynamicsQuery._fields], reference=expected)
