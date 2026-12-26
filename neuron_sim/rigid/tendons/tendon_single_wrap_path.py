# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched path prefixes.
"""Produce the actual path for site–sphere/cylinder–site tendons."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.tendons.tendon.static import geom_indices
from neuron_sim.rigid.tendons.tendon_wrap import reference as _tendon_wrap

OPERATOR = Operator(
    name="tendon_single_wrap_path",
    summary="Produce the current path for site-sphere-site and site-cylinder-site tendons.",
    reference=("tendon_single_wrap_path",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def tendon_single_wrap_path(m, d):
    """Return (path_obj, path_xpos, ten_wrapnum) for tendon_path_pair_write.

    Each (environment, model tendon) has four slots; only the counted prefix
    is valid. Tendons other than a single site–geom–site triplet have count zero.
    """
    m = m.cast(d.dtype)
    shape = (d.nenv, m.ntendon)
    path_obj = np.full((*shape, 4), -1, dtype=np.int32)
    path_xpos = np.zeros((*shape, 4, 3), dtype=d.dtype)
    ten_wrapnum = np.zeros(shape, dtype=np.int32)
    tendon, site0, site1, geom, side, sphere, *_ = geom_indices(m)
    single = m.tendon_num[tendon] == 3
    tendon, site0, site1, geom, side, sphere = (field[single] for field in (tendon, site0, site1, geom, side, sphere))
    if tendon.size:
        start, end = d.site_xpos[:, site0], d.site_xpos[:, site1]
        arc, first, second = _tendon_wrap.wrap(
            start, end, d.geom_xpos[:, geom], d.geom_xmat[:, geom], m.geom_size[geom, 0],
            d.site_xpos[:, np.maximum(side, 0)], side >= 0, sphere)
        wrapped = arc >= 0
        path_obj[:, tendon, 1:3] = np.where(wrapped, geom, -1)[..., None]
        path_xpos[:, tendon, 0] = start
        path_xpos[:, tendon, 1] = np.where(wrapped[..., None], first, end)
        path_xpos[:, tendon, 2] = second
        path_xpos[:, tendon, 3] = end
        ten_wrapnum[:, tendon] = np.where(wrapped, 4, 2)
    return path_obj, path_xpos, ten_wrapnum
