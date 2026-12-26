# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: include/mujoco/mjdata.h, src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""MuJoCo 4.1.0 mjData path fields (mjdata.h), batched on the leading axis.

For environment e and tendon t, start = ten_wrapadr[e, t] and count =
ten_wrapnum[e, t] delimit [start, start + count) in point records, not
storage rows. Slice wrap_obj[e].reshape(-1) and wrap_xpos[e].reshape(-1, 3)
with that interval, as addTendon does in engine_core_smooth.c. A zero count
means no records. Each environment has capacity for 2*nwrap records; unused
capacity is not part of a path. Object IDs are signed (-1 site, -2 pulley).
"""

from neuron_sim.runtime.layout import FieldSpec

FIELDS = (
    FieldSpec("ten_wrapadr", ("ntendon",), "int", "pos", "ten_wrapadr"),
    FieldSpec("ten_wrapnum", ("ntendon",), "int", "pos", "ten_wrapnum"),
    FieldSpec("wrap_obj", ("nwrap", 2), "int", "pos", "wrap_obj"),
    FieldSpec("wrap_xpos", ("nwrap", 6), "real", "pos", "wrap_xpos"),
)
