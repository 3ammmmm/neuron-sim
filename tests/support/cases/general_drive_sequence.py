"""Mixed scalar drives: continuous C history and independently loadable step entrances."""

import numpy as np

from neuron_sim.runtime import launcher, loader
from neuron_sim.sim import Sim
from tests.support.cases import drive_commit_reference as commit

XML = '''<mujoco>
  <option timestep="0.0078125" gravity="0 0 0"><flag constraint="disable"/></option>
  <worldbody><body>
    <joint name="rail" type="slide" actuatorfrcrange="-1 1"/>
    <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
  </body></worldbody>
  <actuator>
    <general joint="rail" gear="2" ctrlrange="-1 1" gainprm="1.5"/>
    <general joint="rail" gear="-1.5" dyntype="filter" dynprm="0.03125"
             gainprm="2" biastype="affine" biasprm="0.125 -0.5 0.25"/>
    <general joint="rail" gear="-1" gainprm="2" forcerange="-2 2"/>
    <general joint="rail" gear="0.5" dyntype="filterexact" dynprm="0.015625"
             actearly="true" actrange="-0.5 0.5" gainprm="3"/>
  </actuator>
</mujoco>'''

STATE = ('qpos', 'qvel', 'time', 'act')
OUTPUTS = ('ctrl', 'act_dot', 'actuator_force', 'qfrc_actuator', *STATE)
DRIVE = ('ctrl', 'act_dot', 'actuator_force', 'qfrc_actuator', 'act')
SEGMENTS = ('transmission', 'actuation', 'integrate_euler')


def sequence(seed, nenv):
    """Return fresh initial state and raw controls [frame, environment, channel]."""
    rng = np.random.default_rng(seed)

    def jitter(width):
        return rng.integers(-32, 33, (nenv, width)).astype(np.float32) / 512

    initial = dict(qpos=jitter(1) + .25, qvel=jitter(1) - .125, time=np.zeros(nenv, np.float32),
                   act=jitter(2) + np.array([.375, -.25], np.float32))
    pulse = jitter(4) + np.array([1.5, .875, .25, 2], np.float32)
    cancel = jitter(4) + np.array([1.25, .5, 1.25, .25], np.float32)
    zero = np.zeros_like(pulse)
    return initial, np.stack([zero, pulse, cancel, -pulse, -cancel, zero, zero])


def advance(inputs):
    """C step; drive_act is a prediction until the public step commits act."""
    call = commit.Call(XML, inputs['ctrl'], 'step', 'general_drive_step')
    return commit.reference(call, dict(inputs, act_dot=np.zeros_like(inputs['act'])))


def reference(inputs):
    return criteria(advance(inputs))


def criteria(frame):
    expected = {name: frame[name].astype(np.float32) for name in OUTPUTS}
    rules = {name: dict(kind='float') for name in OUTPUTS}
    rules['ctrl'] = dict(kind='exact')
    terms = frame['actuator_force'] * [2, -1.5, -1, .5]
    rules['qfrc_actuator'] = dict(kind='sum', terms=terms.T[:, :, None], rounds=1)
    return expected, rules


def replay(initial, controls, *, probe_device='reference'):
    """Run the public reference continuously; never feed the separate drive probe back into it."""
    nenv = len(initial['act'])
    sim = Sim(XML, nenv=nenv, device='reference', dtype=np.float32)
    sim.write(**initial)
    model = loader.put_model(loader.compile_source(XML)).cast(np.float32)
    data = loader.make_data(model, nenv, np.float32)
    for ctrl in controls:
        sim.write(ctrl=ctrl)
        entrance = sim.read(*STATE, 'ctrl')
        probe = data.replace(**{name: value.copy() for name, value in entrance.items()})
        for segment in ('kinematics', 'transmission', 'velocity', 'general_drive_step'):
            device = probe_device if segment == 'general_drive_step' else 'reference'
            probe = launcher.run_segment(model, probe, segment, device=device)
        predicted = {name: getattr(probe, name).copy() for name in DRIVE}
        sim.forward()
        first = sim.read(*OUTPUTS)
        sim.forward()
        second = sim.read(*OUTPUTS)
        sim.step()
        yield dict(entrance=entrance, predicted=predicted, first=first, second=second, step=sim.read(*OUTPUTS))


def cases(capability, seed):
    """The runner resets before every step, so supply the whole entrance each time."""
    for nenv in (128, 129):
        state, controls = sequence(seed, nenv)
        for index, ctrl in enumerate(controls):
            inputs = dict(state, ctrl=ctrl)
            frame = advance(inputs)
            yield dict(name=f'general_drive_{nenv}_{index}', capability=capability, source=XML,
                       nenv=nenv, inputs={name: value.copy() for name, value in inputs.items()},
                       segments=SEGMENTS, models=dict.fromkeys(SEGMENTS, 'actuator'),
                       outputs=OUTPUTS, reference=reference)
            state = {name: frame[name].astype(np.float32) for name in STATE}
