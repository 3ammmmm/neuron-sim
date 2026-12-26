# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: local ordered chain records.
"""World-space path of a site-to-site chain of cylinders."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.tendons.tendon.static import chain_indices
from neuron_sim.rigid.tendons.tendon_chain.reference import _wrap_chain

OPERATOR = Operator(
    name="tendon_multi_path",
    summary="World-space path of a site-to-site chain of cylinders.",
    reference=("tendon_multi_path",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def tendon_multi_path(model, data, env, tendon):
    """Return (object IDs, world XYZ) for one environment and one complete chain."""
    for chain in chain_indices(model):
        index, _, sites, geom, side, _, _, graph = chain
        if index == tendon and model.tendon_num[index] == geom.size + 2:
            break
    else:
        raise NotImplementedError("expected a tendon consisting of one multi-cylinder chain")

    origin = data.geom_xpos[env, geom[0]]
    frame = data.geom_xmat[env, geom[0]]
    endpoints = data.site_xpos[env, sites]
    world = np.concatenate((endpoints[:1], data.geom_xpos[env, geom], endpoints[1:]))
    points = (world - origin) @ frame
    guide = (data.site_xpos[env, side] - origin) @ frame
    seq, start, end, _, arc = _wrap_chain(points[None, :, :2], guide[None, :, :2], graph)

    active = seq[0, 1:-1] != geom.size + 1
    obj = geom[seq[0, 1:-1][active] - 1]
    straight = np.hypot.reduce(end[0] - start[0], axis=-1)
    planar = straight.sum() + arc.sum()
    slope = (points[-1, 2] - points[0, 2]) / planar if planar > 1e-15 else points.dtype.type(0)
    steps = np.stack((straight[:-1][active], arc[0, active]), axis=1)
    xy = np.stack((end[0, :-1][active], start[0, 1:][active]), axis=1).reshape(-1, 2)
    local = np.column_stack((xy, points[0, 2] + slope * np.cumsum(steps)))
    ids = np.concatenate(([-1], obj.repeat(2), [-1]), dtype=np.int32)
    return ids, np.concatenate((endpoints[:1], local @ frame.T + origin, endpoints[1:]))
