"""Two independent loaded sliders with signed gearing and asymmetric limits."""

from dataclasses import replace

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.actuation.pd.implicit_pd_loaded_step import static as schema
from neuron_sim.actuation.pd.implicit_pd_loaded_step import reference as implicit_pd_loaded_step
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.types import make_data_class

SOURCE = '''<mujoco>
  <option timestep="0.0625" gravity="0 0 0"/>
  <worldbody>
    <body><joint name="first" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body>
    <body><joint name="second" type="slide" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="3" diaginertia="1 1 1"/></body>
  </worldbody>
  <actuator>
    <motor joint="first" gear="2" forcelimited="true" forcerange="-3 4"/>
    <motor joint="second" gear="-1.5" forcelimited="true" forcerange="-4 3"/>
  </actuator>
</mujoco>'''
CURVES = dict(pd_speed=np.array([[0, 1, 3], [0, 1.5, 4]], np.float32),
              pd_drive=np.array([[6, 3, 0], [5, 2, 0]], np.float32),
              pd_brake=np.array([[5, 2, 1], [6, 3.5, 1.5]], np.float32))
STATE = ('qpos', 'qvel', 'time')
RESPONSE = ('qfrc_actuator', 'qacc')
HISTORY = (*schema.HISTORY, 'pd_valid')
OUTPUTS = (*STATE, *RESPONSE, *HISTORY, 'actuator_force', 'actuator_velocity', 'qfrc_applied',
           'qacc_warmstart', 'qfrc_constraint')


def sequence(nenv):
    def batch(pair):
        return np.tile(np.array(pair, np.float32), (nenv, 1))

    velocity = np.linspace(-1.25, 1.25, nenv, dtype=np.float32)
    start = dict(qpos=batch([.125, -.125]), qvel=np.column_stack((velocity, -velocity)),
                 time=np.zeros(nenv, np.float32))
    mass = loader.compile_source(SOURCE).body_mass[1:]
    initial = dict(mass_response=np.tile(np.diag(1 / mass).astype(np.float32), (nenv, 1, 1)),
                   pd_kp=batch([12, 10]), pd_kd=batch([2, 1]),
                   pd_selected=np.ones((nenv, 2), bool), pd_enabled=np.ones((nenv, 2), bool))
    frames = [dict(pd_target_length=batch([target, -target]), pd_target_velocity=batch([target / 4, -target / 4]),
                   qfrc_applied=batch([load, -load])) for target, load in ((3, 2), (3, -2), (-3, 0), (.25, 1))]
    return start, initial, frames


def limits(entry, fault=None):
    """Scalar implicit solve for diagonal transmission, before and after each limiter."""
    model = loader.compile_source(SOURCE)
    gear = model.actuator_gear[:, 0]
    response = 1 / model.body_mass[1:]
    timestep = model.opt.timestep
    slope = entry['pd_kd'].astype(float) + timestep * entry['pd_kp']
    free = entry['qvel'] + timestep * response * entry['qfrc_applied']
    error = entry['pd_target_length'] - gear * entry['qpos']
    rhs = entry['pd_kp'] * error + entry['pd_kd'] * entry['pd_target_velocity'] - slope * gear * free
    raw = rhs / (1 + timestep * slope * gear**2 * response)
    clipped = raw if fault == 'unlimited' else np.clip(raw, *model.actuator_forcerange.T)
    speed = gear * entry['qvel']
    if fault == 'stationary':
        speed = np.zeros_like(speed)
    braking = speed * clipped < 0

    def interpolate(table):
        return np.column_stack([np.interp(abs(shaft), knots, values) for shaft, knots, values in
                                zip(speed.T, CURVES['pd_speed'], CURVES[table], strict=True)])

    bound = np.where(~braking if fault == 'swapped' else braking, interpolate('pd_brake'), interpolate('pd_drive'))
    return raw, clipped, braking, np.clip(clipped, -bound, bound)


def replay(entry):
    model = loader.put_model(loader.compile_source(SOURCE)).cast(np.float32)
    model = replace(model, arrays={**model.arrays, **CURVES})
    ports = schema.fields(model)
    nenv = len(entry['time'])
    data = make_data_class((*ports, 'qpos'))(nenv, model.dtype, qpos=entry['qpos'], **{
        name: entry.get(name, np.zeros((nenv, *shape), dtype)) for name, (shape, dtype) in ports.items()
    })
    before = transmission.run(model, data)
    result = implicit_pd_loaded_step.run(model, before)
    speed = np.matvec(before.actuator_moment, before.qvel)
    return dict(actuator_velocity=speed, actuator_force=result.actuator_force,
                **{name: getattr(result, name) for name in HISTORY})


def dynamics(entry, force, check_solve):
    model = mujoco.MjModel.from_xml_string(SOURCE)
    rows = []
    for env, command in enumerate(force):
        data = mujoco.MjData(model)
        data.time = entry['time'][env]
        for name in ('qpos', 'qvel', 'qfrc_applied', 'qacc_warmstart'):
            getattr(data, name)[:] = entry[name][env]
        data.ctrl[:] = command
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mujoco.mj_fwdActuation(model, data)
        mujoco.mj_fwdAcceleration(model, data)
        check_solve(model, data, env)
        mujoco.mj_step(model, data)
        rows.append(data)
    return {name: np.array([getattr(row, name) for row in rows]) for name in (*STATE, *RESPONSE)}
