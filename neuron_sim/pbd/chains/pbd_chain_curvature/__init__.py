"""Component-wise XPBD constraints on the curvature of a sampled chain."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_chain_curvature",
    summary="Ordered XPBD projection of each chain node's discrete curvature toward a target, one axis at a time.",
    reference=("ChainCurvatureStep", "pbd_chain_curvature"),
    kernel=("build", "ChainCurvatureStep", "Model", "BINDING", "emit", "prepare", "pbd_chain_curvature"),
    static=(),
    host=(),
    device_entry="pbd_chain_curvature",
    status="simulator",
    internal=False,
)
