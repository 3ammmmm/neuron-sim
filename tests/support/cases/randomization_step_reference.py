"""Identity-addressed payload draws and a two-slider smooth-step reference."""

import mujoco
import numpy as np

from neuron_sim.runtime import launcher, loader
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.io.randomization.payload_randomization.reference import payload_randomization
from tests.support.cases.bounded_budget_reference import random_bounded_budget

SEED = 90731
CHANNEL = 17
DT = 1 / 32
FORCE = (8, -6)
BASE_MASS = (1, 2)


def initial_history(env_ids, episodes, counts, dtype):
    """Keep all row data together; the shared unloaded model has no batch axis."""
    size = len(env_ids)
    if len(np.unique(env_ids)) != size or episodes.shape != (size,) or counts.shape != (size,):
        raise ValueError('expected distinct identities and aligned stream state')
    return dict(env_ids=env_ids.copy(), episodes=episodes.copy(), counts=counts.copy(),
                params=np.zeros((size, 2), dtype), body_mass=np.tile(np.array(BASE_MASS, dtype), (size, 1)),
                body_ipos=np.zeros((size, 2, 3), dtype), body_inertia=np.tile(np.eye(3, dtype=dtype), (size, 2, 1, 1)),
                qpos=np.zeros((size, 2), dtype), qvel=np.zeros((size, 2), dtype))


def redraw(history, selected, *, seed=SEED):
    """Allocate four units between two centered payloads, consuming a two-word block."""
    params = history['params']
    size, dtype = len(params), params.dtype
    _, unit, counts = env_random_stream(seed, history['env_ids'], history['episodes'], CHANNEL,
                                       history['counts'], size=2, selected=selected, dtype=dtype)
    params, committed = random_bounded_budget(
        np.ones_like(params), np.full_like(params, 3), np.full(size, 4, dtype), unit,
        np.broadcast_to([0, 1], params.shape), current=params, selected=selected)
    slots = (size, 2, 1)
    origin = np.zeros((*slots, 3), dtype)
    frames = np.broadcast_to(np.eye(3, dtype=dtype), (*slots, 3, 3))
    bodies, bad = payload_randomization(
        np.array(BASE_MASS, dtype), np.zeros((2, 3), dtype), np.tile(np.eye(3, dtype=dtype), (2, 1, 1)),
        payload_mass=params[..., None], mount_pos=origin, mount_mat=frames, payload_ipos=origin,
        payload_inertia=frames * params[..., None, None, None] / 8, installed=np.ones(slots, bool),
        selected=committed, current=history)
    if bad.any() or not np.array_equal(committed, selected):
        raise ValueError('valid payload draw rejected')
    return {**history, **bodies, 'params': params, 'counts': counts}


def slider_model():
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep="{DT}" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
      <worldbody>
        <body><joint type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
        <body><joint type="slide" axis="0 1 0"/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body>
      </worldbody></mujoco>''')


def randomization_step(history, selected, *, seed=SEED):
    """Commit before the force evaluation. Each row gets a separate unbatched Model."""
    updated = redraw(history, selected, seed=seed)
    model = slider_model()
    dtype = history['qpos'].dtype
    qpos, qvel = np.empty_like(history['qpos']), np.empty_like(history['qvel'])
    for row in range(len(selected)):
        model.body_mass[1:] = updated['body_mass'][row]
        model.body_ipos[1:] = updated['body_ipos'][row]
        model.body_inertia[1:] = updated['body_inertia'][row].diagonal(axis1=-2, axis2=-1)
        state = mujoco.MjData(model)
        mujoco.mj_setConst(model, state)
        state.qpos[:] = history['qpos'][row]
        state.qvel[:] = history['qvel'][row]
        state.qfrc_applied[:] = FORCE
        numpy_ref = loader.put_model(model).cast(dtype)
        data = loader.put_data(model, [state], numpy_ref, dtype)
        result = launcher.run_plan(numpy_ref, data, device='reference')
        if result.flags.any() or result.overflow_count.any():
            raise ValueError('unexpected smooth-step failure')
        qpos[row], qvel[row] = result.qpos[0], result.qvel[0]
    return {**updated, 'qpos': qpos, 'qvel': qvel}
