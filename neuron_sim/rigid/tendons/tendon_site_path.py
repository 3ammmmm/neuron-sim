# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched site-only paths.
"""Produce local path records for straight, site-only spatial tendons."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import WrapType

OPERATOR = Operator(
    name="tendon_site_path",
    summary="Produce local path records for straight site-only spatial tendons.",
    reference=("tendon_site_path",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def tendon_site_path(m, d):
    """Return (path_obj, path_xpos, ten_wrapnum); unsupported tendons have an empty prefix."""
    paths = []
    for tendon, (adr, num) in enumerate(zip(m.tendon_adr, m.tendon_num, strict=True)):
        span = slice(adr, adr + num)
        if np.all(m.wrap_type[span] == WrapType.SITE):
            paths.append((tendon, m.wrap_objid[span]))

    capacity = max((len(sites) for _, sites in paths), default=0)
    shape = (d.nenv, m.ntendon, capacity)
    path_obj = np.full(shape, -1, dtype=np.int32)
    path_xpos = np.zeros((*shape, 3), dtype=d.dtype)
    ten_wrapnum = np.zeros(shape[:2], dtype=np.int32)
    for tendon, sites in paths:
        path_xpos[:, tendon, :len(sites)] = d.site_xpos[:, sites]
        ten_wrapnum[:, tendon] = len(sites)
    return path_obj, path_xpos, ten_wrapnum
