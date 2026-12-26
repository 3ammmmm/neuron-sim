"""Loaded PD reference sequence; frame-indexed outputs are not public Sim ports."""

import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.actuation.pd.implicit_pd_loaded_step import static as schema
from neuron_sim.actuation.pd.implicit_pd_loaded_step import reference as implicit_pd_loaded_step
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.types import make_data_class

SOURCE = '''<mujoco>
  <option timestep="0.0625" gravity="0 0 0"/>
  <worldbody>
    <body><joint name="drive" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body>
    <body><joint name="free" type="slide" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="3" diaginertia="1 1 1"/></body>
  </worldbody>
  <actuator><motor joint="drive" gear="2"/><motor joint="drive" gear="-1.5"/></actuator>
</mujoco>'''
FRAMES = ('positive', 'negative', 'released', 'retargeted')
FIELDS = ('qvel_pred', 'actuator_force', 'qfrc_actuator', 'qvel', 'qpos')


def sequence_inputs(nenv, seed, dtype=np.float32):
    """Environment first, then frame for targets and external loads only."""
    rng = np.random.default_rng(seed)
    samples = rng.uniform(-1, 1, (nenv, 6, 2)).astype(dtype)
    qpos, qvel, length, speed, load, variation = samples.transpose(1, 0, 2)
    mass = np.array([2, 3], dtype) + variation / 2
    response = np.zeros((nenv, 2, 2), dtype)
    response[:, [0, 1], [0, 1]] = 1 / mass
    length = length / 8 + np.array([.5, -.25], dtype)
    speed = speed / 4 + np.array([.75, -.5], dtype)
    load = 2 + load
    zero = np.zeros_like(load)
    return dict(qpos=qpos / 8, qvel=qvel / 4, mass_response=response,
                pd_kp=np.tile(np.array([8, 4], dtype), (nenv, 1)),
                pd_kd=np.tile(np.array([2, 1], dtype), (nenv, 1)),
                pd_target_length=np.stack((length, length, length, -length), axis=1),
                pd_target_velocity=np.stack((speed, speed, speed, -speed), axis=1),
                qfrc_applied=np.stack((load, -load, zero, zero), axis=1))


def replay(inputs):
    """Yield each formal entry, its free prediction, submission and Euler state."""
    dtype = inputs['qpos'].dtype
    nenv = len(inputs['qpos'])
    model = loader.put_model(loader.compile_source(SOURCE)).cast(dtype)
    ports = schema.fields(model)
    data = make_data_class((*ports, 'qpos'))(nenv, dtype, qpos=inputs['qpos'], **{
        name: np.zeros((nenv, *shape), kind) for name, (shape, kind) in ports.items()
    })
    data.pd_selected[:] = data.pd_enabled[:] = True
    data = data.replace(**{name: inputs[name] for name in ('qvel', 'mass_response', 'pd_kp', 'pd_kd')})
    timestep = dtype.type(model.opt.timestep)
    for index, frame in enumerate(FRAMES):
        entry = transmission.run(model, data).replace(**{
            name: inputs[name][:, index] for name in ('pd_target_length', 'pd_target_velocity', 'qfrc_applied')
        })
        prediction = entry.qvel + timestep * np.matvec(entry.mass_response, entry.qfrc_applied)
        result = implicit_pd_loaded_step.run(model, entry)
        total = result.qfrc_actuator + entry.qfrc_applied
        velocity = entry.qvel + timestep * np.matvec(entry.mass_response, total)
        data = result.replace(qvel=velocity, qpos=entry.qpos + timestep * velocity)
        yield frame, entry, dict(qvel_pred=prediction, actuator_force=result.actuator_force,
                                 qfrc_actuator=result.qfrc_actuator, qvel=velocity, qpos=data.qpos)


def _solve_rule(entry, timestep):
    moment = entry.actuator_moment.astype(float)
    response = entry.mass_response.astype(float)
    gain = entry.pd_kp.astype(float)
    slope = entry.pd_kd + timestep * gain
    free = entry.qvel + timestep * np.matvec(response, entry.qfrc_applied)
    error = entry.pd_target_length.astype(float) - entry.actuator_length
    rhs = gain * error + entry.pd_kd.astype(float) * entry.pd_target_velocity - slope * np.matvec(moment, free)
    matrix = np.eye(moment.shape[1]) + (timestep * slope[..., None]) * (moment @ response @ moment.swapaxes(1, 2))
    return dict(kind='solve', matrix=matrix, rhs=rhs, rounds=1)


def reference(inputs):
    outputs, rules = {}, {}
    timestep = loader.compile_source(SOURCE).opt.timestep
    for frame, entry, values in replay(inputs):
        for name, value in values.items():
            key = f'{frame}_{name}'
            outputs[key] = value
            rules[key] = _solve_rule(entry, timestep) if name == 'actuator_force' else dict(kind='float')
    return outputs, rules


def cases(capability, seed):
    for nenv in (128, 129):
        yield dict(name=f'loaded_pd_{nenv}', capability=capability, source=SOURCE, nenv=nenv,
                   inputs=sequence_inputs(nenv, seed), segments=(schema.BINDING.segment,), models={},
                   outputs=tuple(f'{frame}_{name}' for frame in FRAMES for name in FIELDS), reference=reference)
