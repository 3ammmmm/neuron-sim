# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched, fixed contact slots.
"""Contact-only part of mj_rnePostConstraint."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Data, Model


def postconstraint_contact_wrench(m: Model, d: Data, local_force: np.ndarray) -> np.ndarray:
    """Map decoded (env, slot, force:torque) to (env, body, world torque:force)."""
    result = np.zeros((d.nenv, m.nbody, 6), dtype=local_force.dtype)
    address = make_constraint_layout(m).contact_efc_address
    slots = np.flatnonzero(address >= 0)
    valid = (d.contact_cand[:, slots] >= 0) & (d.contact_geom[:, slots] >= 0).all(axis=-1)
    env, index = np.nonzero(valid & d.efc_active[:, address[slots]])
    slot = slots[index]
    frame = d.contact_frame[env, slot]
    force = np.einsum('ni,nij->nj', local_force[env, slot, :3], frame)
    torque = np.einsum('ni,nij->nj', local_force[env, slot, 3:], frame)
    bodies = m.geom_bodyid[d.contact_geom[env, slot]]
    contact, side = np.nonzero(bodies != 0)
    body = bodies[contact, side]
    target = env[contact]
    offset = d.contact_pos[target, slot[contact]] - d.subtree_com[target, m.body_rootid[body]]
    moment = torque[contact] + np.cross(offset, force[contact])
    wrench = np.concatenate((moment, force[contact]), axis=-1)
    np.add.at(result, (target, body), np.where(side[:, None] == 0, -wrench, wrench))
    return result
