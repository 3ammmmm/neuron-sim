"""Reconstruct sleeping bodies in a prescribed moving frame before solving."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_moving_frame",
    summary="Rebuild sleeping bodies from their support frames and wake islands whose motion or support is not consistent.",
    reference=("RELATIVE", "ACCELERATION", "SWITCH", "MISSING", "CONFLICT", "EXTERNAL", "MIXED",
               "MovingFrame", "run"),
    kernel=("build", "BINDING", "Dimensions", "MovingFrame", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
