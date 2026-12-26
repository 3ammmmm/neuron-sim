# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched local spool records.
"""World-space records for the SPOOL branch of tendonChain."""

import numpy as np

from neuron_sim.rigid.tendons.tendon.static import spool_indices
from neuron_sim.rigid.tendons.tendon_spool.reference import _planar


def spool_path_records(m, d):
    """Yield (tendon, path_obj, path_xpos, count) per spool run in model order.

    Both bounding sites are included; a shared site must be joined only once
    when composing runs. Only the first count[env] slots of each row are valid.
    """
    m = m.cast(d.dtype)
    for tendon, _, sites, geom, side, _, _, joint, qadr, initial, graphs, paid in spool_indices(m):
        frame = d.geom_xmat[:, geom[0]]
        origin = d.geom_xpos[:, geom[:1]]
        anchors = d.site_xpos[:, sites]
        world = np.concatenate((anchors[:, :1], d.geom_xpos[:, geom], anchors[:, 1:]), axis=1)
        points = np.einsum('eki,eij->ekj', world - origin, frame)
        guides = np.einsum('eki,eij->ekj', d.site_xpos[:, side] - origin, frame)
        prediction = initial + (d.qpos[:, qadr] - m.qpos0[qadr])
        aligned = np.sum(frame[:, :, 2] * d.xaxis[:, joint], axis=1) >= 0
        seq, start, end, _, arc = _planar(points[..., :2], guides[..., :2], m.geom_size[geom[0], 0],
                                          np.where(aligned, -prediction, prediction), graphs, paid)

        straight = np.hypot.reduce(end - start, axis=-1)
        arrival = np.cumsum(straight + np.pad(arc, ((0, 0), (1, 0))), axis=1)
        length = arrival[:, -1:]
        slope = np.divide(points[:, -1:, 2] - points[:, :1, 2], length,
                          out=np.zeros_like(length), where=length > 1e-15)
        distance = np.stack((arrival[:, :-1], arrival[:, :-1] + arc), axis=2)
        xy = np.stack((end[:, :-1], start[:, 1:]), axis=2)
        height = points[:, :1, 2, None] + slope[..., None] * distance
        local = np.concatenate((xy, height[..., None]), axis=-1)
        contacts = np.einsum('ekpj,eij->ekpi', local, frame) + origin[:, :, None]

        nodes = seq[:, 1:-1]
        active = (nodes > 0) & (nodes <= geom.size)
        env, slot = np.nonzero(active)
        entry = 2 * np.cumsum(active, axis=1)[env, slot] - 1
        count = 2 + 2 * np.sum(active, axis=1, dtype=np.int32)
        obj = np.full((d.nenv, 2 + 2 * geom.size), -1, dtype=np.int32)
        xpos = np.zeros((*obj.shape, 3), dtype=d.dtype)
        pair = entry[:, None] + np.arange(2)
        obj[env[:, None], pair] = geom[nodes[env, slot] - 1, None]
        xpos[env[:, None], pair] = contacts[env, slot]
        xpos[:, 0] = anchors[:, 0]
        xpos[np.arange(d.nenv), count - 1] = anchors[:, 1]
        yield tendon, obj, xpos, count
