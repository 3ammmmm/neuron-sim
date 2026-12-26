"""Friction brakes that share one stopping budget per shaft and heat up as they work."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="friction_brake_drive",
    summary="Advance batched friction brakes that share a stopping impulse per shaft, with thermal fade.",
    reference=("BrakeResult", "run"),
    kernel=("build", "BINDING", "BrakeSpec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
