# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched site/pulley records.
"""Local mj_tendon path for a compiled spatial tendon without geometry wraps."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import WrapType

OPERATOR = Operator(
    name="tendon_pulley_path",
    summary="Local tendon path for a compiled spatial tendon without geometry wraps.",
    reference=("tendon_pulley_path",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def tendon_pulley_path(model, site_xpos, tendon):
    """Return valid wrap_obj (env, point) and wrap_xpos (env, point, 3) in model order."""
    start = model.tendon_adr[tendon]
    count = model.tendon_num[tendon]
    path = slice(start, start + count)
    kinds = model.wrap_type[path]
    sites = kinds == WrapType.SITE
    if not np.all(sites | (kinds == WrapType.PULLEY)):
        raise ValueError("tendon_pulley_path requires a site/pulley path")
    wrap_obj = np.full((site_xpos.shape[0], count), -2, dtype=np.int32)
    wrap_xpos = np.zeros((*wrap_obj.shape, 3), dtype=site_xpos.dtype)
    wrap_obj[:, sites] = -1
    wrap_xpos[:, sites] = site_xpos[:, model.wrap_objid[path][sites]]
    return wrap_obj, wrap_xpos
