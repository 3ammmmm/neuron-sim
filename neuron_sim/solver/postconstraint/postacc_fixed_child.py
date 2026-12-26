# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched zero-DoF case only.
"""Fixed-body propagation in the common COM frame of mj_rnePostConstraint."""

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import gather_static

OPERATOR = Operator(
    name="postacc_fixed_child",
    summary="Copy the acceleration of each fixed body from its nearest moving ancestor.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, model, cacc):
    """Gather all six COM-frame components into a new caller-owned tile.

    Resolve fixed chains at emission time. Each source indexes the borrowed
    input, never an intermediate fixed-body row or another environment.
    """
    if cacc.shape != (model.nbody, 6):
        raise ValueError('cacc must have one six-component acceleration per body')
    sources = list(range(model.nbody))
    for body in range(1, model.nbody):
        if model.body_dofnum[body] == 0:
            sources[body] = sources[int(model.body_parentid[body])]
    return gather_static(cx, cacc, sources)
