"""Replay a scalar general-drive schedule through independent NumPy reference and C rollouts."""

from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing

XML = '''
<mujoco>
  <option timestep="0.0078125" gravity="0 0 0"><flag constraint="disable"/></option>
  <worldbody>
    <body>
      <joint name="rotor" type="hinge"/>
      <inertial pos="0 0 0" mass="2" diaginertia="2 2 2"/>
    </body>
    <body>
      <joint name="rail" type="slide"/>
      <inertial pos="0 0 0" mass="4" diaginertia="1 1 1"/>
    </body>
  </worldbody>
  <actuator>
    <general joint="rotor" gear="{gear}" gainprm="1.5" ctrlrange="-1 1"/>
    <general joint="rotor" gear="-1.5" dyntype="filter" dynprm="0.03125"
             gaintype="affine" gainprm="{gain} 0.5 -0.25" biastype="affine" biasprm="{bias} -0.5 0.25"/>
    <general joint="rail" gear="-1" gainprm="2"/>
    <general joint="rail" gear="0.5" dyntype="filterexact" dynprm="0.015625"
             actearly="true" actrange="-0.5 0.5" gainprm="3"/>
  </actuator>
</mujoco>'''

CHECKS = {
    'transmission': ('actuator_length', 'actuator_moment'),
    'actuation': ('act_dot', 'actuator_force', 'qfrc_actuator'),
    'forward': ('qacc',),
    'integrate_euler': ('act', 'qvel', 'qpos', 'time', 'qacc_warmstart'),
}
FIELDS = ('ctrl', *(name for names in CHECKS.values() for name in names))


@dataclass(frozen=True)
class Schedule:
    xml: tuple[str, ...]
    initial: dict[str, np.ndarray]
    ctrl: np.ndarray


def workpoint(dtype, nenv=7):
    base = XML.format(gear=2, gain=2, bias=0.125)
    tuned = XML.format(gear=2, gain=3, bias=-0.25)
    reverse = XML.format(gear=-2, gain=3, bias=-0.25)
    offset = np.arange(nenv, dtype=dtype)[:, None] / 256
    initial = {name: np.array(values, dtype=dtype) + offset for name, values in (
        ('qpos', [0.25, -0.125]), ('qvel', [-0.125, 0.25]), ('act', [0.375, -0.25]))}
    pulse = np.array([1.5, -0.75, 0.25, 2], dtype=dtype) - offset
    switch = np.array([-0.625, 1, -0.5, -1.5], dtype=dtype) + offset
    zero = np.zeros_like(pulse)
    ctrl = np.stack([pulse, switch, switch, switch, zero, zero, -pulse])
    return Schedule((base, base, tuned, reverse, reverse, base, base), initial, ctrl)


def replay(schedule):
    """Return detached end-of-step frames; forces and derivatives belong to the step entrance."""
    dtype = schedule.ctrl.dtype
    models = {xml: loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(dtype)
              for xml in dict.fromkeys(schedule.xml)}
    data = loader.make_data(models[schedule.xml[0]], schedule.ctrl.shape[1], dtype)
    data = data.replace(**{name: value.copy() for name, value in schedule.initial.items()})
    frames = []
    for xml, ctrl in zip(schedule.xml, schedule.ctrl, strict=True):
        data = launcher.run_plan(models[xml], data.replace(ctrl=ctrl.copy()), device='reference', nstep=1)
        frames.append({name: getattr(data, name).copy() for name in FIELDS})
    return frames


def _field(state, name):
    if name != 'actuator_moment':
        return getattr(state, name)
    moment = np.zeros((state.actuator_force.size, state.qvel.size))
    mujoco.mju_sparse2dense(moment, state.actuator_moment, state.moment_rownnz,
                           state.moment_rowadr, state.moment_colind)
    return moment


def check_replay(schedule, frames):
    models = {xml: mujoco.MjModel.from_xml_string(xml) for xml in dict.fromkeys(schedule.xml)}
    states = [mujoco.MjData(models[schedule.xml[0]]) for _ in range(schedule.ctrl.shape[1])]
    for index, state in enumerate(states):
        for name, values in schedule.initial.items():
            getattr(state, name)[:] = values[index]
    for step, (xml, ctrl, frame) in enumerate(zip(schedule.xml, schedule.ctrl, frames, strict=True)):
        np.testing.assert_array_equal(frame['ctrl'], ctrl, strict=True)
        for state, command in zip(states, ctrl, strict=True):
            state.ctrl[:] = command
            mujoco.mj_step(models[xml], state)
        for segment, names in CHECKS.items():
            expected = {name: np.stack([_field(state, name) for state in states]) for name in names}
            try:
                testing.assert_fields(frame, expected, segment, dtype=ctrl.dtype)
            except AssertionError as error:
                raise AssertionError(f'step {step}, {segment}: {error}') from error
