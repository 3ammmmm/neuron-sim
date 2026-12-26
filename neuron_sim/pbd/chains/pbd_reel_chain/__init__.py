"""Fixed-capacity, variable-length open chains with unilateral XPBD tension."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_reel_chain",
    summary="Reeled open chains whose deployed length follows a clamped reel speed, with unilateral XPBD tension.",
    reference=("ReelChainStep", "pbd_reel_chain"),
    kernel=("build", "Model", "ReelChainStep", "BINDING", "emit", "prepare", "unpack", "pbd_reel_chain"),
    static=(),
    host=(),
    device_entry="pbd_reel_chain",
    status="simulator",
    internal=False,
)
