# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""World cacc initialization from MuJoCo 4.1.0 engine_core_smooth.c, adapted to NKI."""

from neuron_sim.ops.operator import Operator
from neuron_sim.types import DisableBit

OPERATOR = Operator(
    name="postacc_world_seed",
    summary="World body acceleration seed: zero angular part and negative gravity as linear part.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, model):
    """Return a caller-owned [128, G, 1, 6] SBUF tile: angular zero, then linear -g (or zero)."""
    seed = cx.temp(1, 6)
    cx.issue('fill', seed, seed, 0.)
    if not model.opt.disableflags & DisableBit.GRAVITY:
        for axis, gravity in enumerate(model.opt.gravity):
            if gravity != 0:
                component = seed.cols(3 + axis)
                cx.issue('fill', component, component, -float(gravity))
    return seed
