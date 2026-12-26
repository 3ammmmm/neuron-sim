# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched path offsets.
"""Assemble mj_tendon's public path fields from the current local paths."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.tendons.tendon_path_pair_write import tendon_path_pair_write

OPERATOR = Operator(
    name="tendon_path_outputs",
    summary="Assemble the public tendon path fields from the current local paths.",
    reference=("tendon_path_outputs",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def tendon_path_outputs(path_obj, path_xpos, ten_wrapnum, nwrap):
    """Pack valid (env, tendon, point) prefixes of IDs and XYZs into 2*nwrap points per env."""
    ten_wrapnum = np.array(ten_wrapnum, dtype=np.int32, copy=True)
    ten_wrapadr = np.zeros_like(ten_wrapnum)
    np.cumsum(ten_wrapnum[:, :-1], axis=1, out=ten_wrapadr[:, 1:])
    nenv = ten_wrapnum.shape[0]
    wrap_obj = np.zeros((nenv, nwrap, 2), dtype=np.int32)
    wrap_xpos = np.zeros((nenv, nwrap, 6), dtype=path_xpos.dtype)
    tendon_path_pair_write(ten_wrapadr, ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos)
    return ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos
