# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched fixed contact slots.
"""Sum positive contact normals whose oriented rays intersect the owning site."""

import numpy as np

from neuron_sim.sensors.core.touch_sensor.static import BINDING, normal_rows
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.render.core.ray import reference as ray
from neuron_sim.sensors.core.sensor.reference import run_family


def _read(model, data, layout):
    values = np.zeros((data.nenv, len(layout.address)), dtype=data.dtype)
    force = np.zeros_like(data.contact_cand, dtype=data.dtype)
    for slot, start, width in normal_rows(model):
        active = (data.contact_cand[:, slot] >= 0) & data.efc_active[:, start]
        force[:, slot] = np.where(active, data.efc_force[:, start:start + width].sum(axis=1), 0)
    env, slot = np.nonzero((force > 0) & (data.contact_geom >= 0).all(axis=-1))
    if not len(env):
        return values
    bodies = model.geom_bodyid[data.contact_geom[env, slot]]
    normal = data.contact_frame[env, slot].reshape(-1, 9)[:, :3]
    direction = _math.normalize(normal * force[env, slot, None])
    for column, site in enumerate(layout.sensor_objid):
        owner = bodies == model.site_bodyid[site]
        selected = owner.any(axis=1)
        batch = env[selected]
        point = data.contact_pos[batch, slot[selected]] - data.site_xpos[batch, site]
        vector = np.where(owner[selected, 1, None], -direction[selected], direction[selected])
        rotation = data.site_xmat[batch, site].reshape(-1, 3, 3)
        local = np.einsum('ei,eij->ej', point, rotation)
        axis = np.einsum('ei,eij->ej', vector, rotation)
        hit = ray.ray_geom(model.site_size[site], local, axis, model.site_type[site]) >= 0
        np.add.at(values[:, column], batch[hit], force[batch[hit], slot[selected][hit]])
    return values


def run(m, d):
    return run_family(m, d, 3, dict.fromkeys(BINDING.sensor_types, _read))
